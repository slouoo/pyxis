"""High-throughput Linux multiprocessing MCTS search runner for StereoLinkGPT-v2 (Part I Benchmark5).

Runs apples-to-apples comparisons between `baseline_v1` and `part1_optimized_v2` on the 5 classic
targets (`parp1`, `fa7`, `5ht1b`, `braf`, `jak2`) using the exact same frozen StereoLinkGPT-native-v1
base model, exact same 512-group `hv384_pareto128` LoRA adapters, and exact same QVina02 receptors.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import json
import math
import multiprocessing as mp
import os
import random
import signal
import sqlite3
import sys
import tempfile
import time
import traceback
from collections import deque
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pyxis.config import (
    BENCHMARK5_TARGETS,
    EXTRA10_TARGETS,
    Part1Config,
    SERVER_BENCHMARK5_LORA_ROOT,
    SERVER_CHEMBL_TRAIN_DIR,
    SERVER_EXTRA10_LORA_ROOT,
    SERVER_NATIVE_BASE,
    SERVER_NATIVE_BASE_SHA,
    SERVER_NATIVE_MODEL_SRC,
    SERVER_VOCAB,
    SERVER_VOCAB_SHA,
    STRICT_QED_MIN,
    STRICT_SA_MAX,
    apply_budget_dynamic_schedule,
    get_extra10_target_geometry,
    make_baseline_v1_config,
    make_part1_v2_config,
    make_part1_v2_le_hybrid_config,
    make_part1_v21_compact_mw_config,
    make_part1_v22_pareto_compact_div_config,
    make_part1_v23_feasible_gated_config,
    make_part1_v24_dynamic_budget_config,
    make_part4_ablation_config,
)
from pyxis.search.delayed_utility import _resolve_mw
from pyxis.search.mcts import (
    CompactLedger,
    RolloutSelectorV2,
    build_dynamic_prefix_archive,
    json_digest,
    prefix_mother_score,
    select_prefix_rows,
)
from pyxis.search.surrogate import TransformedExtraTreesSurrogate, train_surrogate_from_training_scores
from pyxis.search.prefix_pool import (
    build_hybrid_prefixes,
    build_target_aware_prefixes,
    extract_top_chembl37_scaffolds,
)

# Fork-shared globals initialized once in parent before pool creation (CPU-only, zero CUDA before fork).
_BASE_POLICY = None
_MODS: dict[str, Any] = {}
_SURROGATE_CACHE: dict[str, TransformedExtraTreesSurrogate] = {}


def _ensure_imports() -> dict[str, Any]:
    if _MODS:
        return _MODS
    from pyxis.codec import brics_codec
    from pyxis.model import native_policy
    from pyxis.model.morl import scoring as morl_scoring
    from pyxis.search.runtime import mcts, scoring, search_chemistry, shared

    _MODS.update(native=native_policy, codec=brics_codec, mcts=mcts, scoring=scoring,
                 search_chemistry=search_chemistry, shared=shared, morl_scoring=morl_scoring)
    return _MODS


def _fast_chem_enabled() -> bool:
    return (os.environ.get("PYXIS_FAST_CHEM_STAGES", "").strip().lower()
            in {"1", "true", "yes"} and hasattr(os, "fork"))


def _install_fast_chem_stages_hook(scoring_mod: Any) -> bool:
    if not _fast_chem_enabled():
        return False
    cls = scoring_mod.EvidenceDocking
    if getattr(cls, "_pyxis_fast_chem_patched", False):
        return True
    orig_stage = cls._stage

    def stage(self, cmd, timeout, out, tag):
        if not (tag in ("gen3d", "convert") and isinstance(cmd, (list, tuple))
                and len(cmd) >= 6 and cmd[3] in ("chem_gen", "chem_convert")):
            return orig_stage(self, cmd, timeout, out, tag)

        started = time.monotonic()
        timed = False
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as capture:
            pid = os.fork()
            if pid == 0:
                try:
                    os.setsid()
                    os.dup2(capture.fileno(), 1)
                    os.dup2(capture.fileno(), 2)
                    # Fresh streams avoid inherited buffers and capture Python-level output.
                    sys.stdout = open(1, "w", encoding="utf-8", closefd=False)
                    sys.stderr = open(2, "w", encoding="utf-8", closefd=False)
                    chem = scoring_mod._gen if cmd[3] == "chem_gen" else scoring_mod._convert
                    chem(cmd[4], cmd[5])
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(0)
                except BaseException:
                    try:
                        traceback.print_exc()
                        sys.stdout.flush()
                        sys.stderr.flush()
                    finally:
                        os._exit(1)

            def wait_until(deadline):
                while True:
                    child, status = os.waitpid(pid, os.WNOHANG)
                    if child:
                        return status
                    if time.monotonic() >= deadline:
                        return None
                    time.sleep(0.01)

            def signal_child(sig):
                try:
                    os.killpg(pid, sig)
                except ProcessLookupError:
                    # A short timeout can expire before setsid().
                    os.kill(pid, sig)

            status = wait_until(started + timeout)
            if status is None:
                timed = True
                signal_child(signal.SIGTERM)
                status = wait_until(time.monotonic() + 2)
                if status is None:
                    signal_child(signal.SIGKILL)
                    _, status = os.waitpid(pid, 0)
            capture.seek(0)
            stdout = capture.read()

        rc = (os.WEXITSTATUS(status) if os.WIFEXITED(status) else
              -os.WTERMSIG(status) if os.WIFSIGNALED(status) else 1)
        stdout_path = out / (tag + ".stdout")
        with stdout_path.open("x") as stream:
            stream.write(stdout)
        info = {"command": list(cmd), "timeout_seconds": timeout, "timed_out": timed,
                "returncode": rc, "elapsed_seconds": time.monotonic() - started,
                "stdout": scoring_mod.binding(stdout_path)}
        scoring_mod.write_new(out / (tag + ".EXIT.json"), info)
        if timed:
            raise TimeoutError(tag + " timeout")
        if rc != 0:
            raise RuntimeError(tag + " exited " + str(rc) + ": " + stdout[-500:])
        return stdout, info

    cls._stage = stage
    cls._pyxis_fast_chem_patched = True
    return True


def _preload_parent() -> None:
    global _BASE_POLICY
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    mods = _ensure_imports()
    if _fast_chem_enabled():
        try:
            import openbabel.pybel
        except Exception:
            pass
        _install_fast_chem_stages_hook(mods["scoring"])
    _BASE_POLICY = mods["native"].NativePolicy(
        base_checkpoint=str(SERVER_NATIVE_BASE),
        base_sha256=SERVER_NATIVE_BASE_SHA,
        vocab_path=str(SERVER_VOCAB),
        vocab_sha256=SERVER_VOCAB_SHA,
        device="cpu",
        rank=8,
        alpha=16,
        source_model_path=str(SERVER_NATIVE_MODEL_SRC),
    )
    # Pre-load SA scores once before fork
    from pyxis.docking import sascorer as sa_mod
    if sa_mod._fscores is None:
        sa_mod.readFragmentScores()


def _worker_init(threads: int = 2) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(threads)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def _library_index(tree_id: int) -> int | None:
    return None if tree_id % 4 == 0 else ((tree_id // 4) * 3 + (tree_id % 4 - 1)) % 12


def _config_for_arm(arm_name: str, success_target: int, surrogate_mode: str) -> Part1Config:
    if arm_name == "baseline_v1":
        return make_baseline_v1_config(success_target)
    if arm_name == "part1_v2_le_hybrid":
        return make_part1_v2_le_hybrid_config(success_target, surrogate_mode)
    if arm_name == "part1_v21_compact_mw":
        return make_part1_v21_compact_mw_config(success_target, surrogate_mode)
    if arm_name == "part1_v22_pareto_compact_div":
        return make_part1_v22_pareto_compact_div_config(success_target, surrogate_mode)
    if arm_name == "part1_v23_feasible_gated":
        return make_part1_v23_feasible_gated_config(success_target, surrogate_mode)
    if arm_name == "part1_v24_dynamic_budget":
        return make_part1_v24_dynamic_budget_config(success_target, surrogate_mode)
    if arm_name.startswith("ablation_"):
        return make_part4_ablation_config(arm_name, success_target, surrogate_mode)
    cfg = make_part1_v2_config(success_target, surrogate_mode)
    cfg.arm_name = arm_name
    if arm_name == "part1_delayed_surrogate":
        cfg.target_aware_prefix_enabled = False
    return cfg


def build_own_training_static_prefixes(
    training_dir: Path,
    target: str,
    seed: int,
    output_json: Path,
    compact_mw_max: float | None = None,
    compact_max_ha: int | None = None,
    diversity_tanimoto: float | None = None,
    prefix_min_qed: float = 0.5,
    prefix_max_sa: float = 5.0,
) -> dict[str, Any]:
    """Select own-training prefixes, optionally prioritizing compact, strict-qualified mothers."""
    if output_json.exists():
        return json.loads(output_json.read_text(encoding="utf-8"))
    mods = _ensure_imports()
    tok = mods["native"].NativeTokenizer(str(SERVER_VOCAB), SERVER_VOCAB_SHA)
    prefix_from_tokens = mods["codec"].prefix_from_tokens

    scores: dict[str, dict[str, Any]] = {}
    with (training_dir / "scores.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("smiles"):
                scores[r["smiles"]] = r

    eligible = []
    seen = set()
    compact_mothers = set()
    with (training_dir / "trajectories.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            z = json.loads(line)
            tr = z["trajectory"]
            rec = z["record"]
            key = rec.get("smiles")
            if (
                rec.get("status") != "ok"
                or not key
                or key in seen
                or tr.get("termination") != "eos"
                or not (float(rec["qed"]) > prefix_min_qed and float(rec["sa_raw"]) < prefix_max_sa)
            ):
                continue
            seen.add(key)
            ds = float(rec["docking_affinity"])
            q, sa = float(rec["qed"]), float(rec["sa_raw"])
            eligible.append((ds, key, tr, q, sa))
            if compact_mw_max is not None and q > STRICT_QED_MIN and sa < STRICT_SA_MAX:
                mw = _resolve_mw(rec)
                if mw is not None and mw <= compact_mw_max:
                    compact_mothers.add(key)

    eligible.sort(key=lambda x: (x[0], x[1]))
    elites = eligible[:max(12, math.ceil(0.2 * len(eligible)))]
    if compact_mothers:
        preferred = [entry for entry in eligible if entry[1] in compact_mothers]
        fallback = [entry for entry in elites if entry[1] not in compact_mothers]

        def fallback_rank(entry):
            ds, key, _, q, sa = entry
            return prefix_mother_score(ds, key, q, sa, compact_mw_max), key

        elites = preferred + sorted(fallback, key=fallback_rank)

    def candidates() -> Iterator[dict[str, Any]]:
        for ds, key, tr, _, _ in elites:
            try:
                row = prefix_from_tokens(tr["tokens"], tok)
                yield {
                    **row,
                    "canonical_prefix": row["canonical"],
                    "source_kind": "static_training",
                    "tokens_sha256": json_digest(row["tokens"]),
                    "mother": key,
                    "mother_canonical": key,
                    "mother_score": {"docking_affinity": ds},
                }
            except Exception:
                continue

    metadata = {"target": target, "seed": seed, "source_kind": "own_training_v1"}
    if compact_mw_max is not None or compact_max_ha is not None:
        metadata.update(
            source_kind="own_training_v21_compact", compact_mw_max=compact_mw_max, compact_max_ha=compact_max_ha,
        )
    if diversity_tanimoto is not None:
        metadata.update(source_kind="own_training_v22_compact_div", diversity_tanimoto=diversity_tanimoto)
    doc = {"metadata": metadata, "rows": select_prefix_rows(candidates(), compact_max_ha, diversity_tanimoto)}
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def _build_scoring_config(target: str) -> dict[str, Any]:
    cfg = {
        "target": target,
        "activity_bounds": [0, 15],
        "weights": [0.75, 0.20, 0.05],
        "qed_min": 0.0,
        "sa_raw_max": 10.0,
        "docking_cpu": 2,
        "docking_seed": 42,
        "timeout_gen3d": 30,
        "timeout_conversion": 30,
        "timeout_dock": 60,
        "activity_utility": {
            "qed_threshold": 0.5,
            "sa_threshold": 5.0,
            "activity_scale": 15.0,
            "infeasible_offset": 0.05,
            "violation_weight": 0.5,
            "failed_reward": -2.0,
        },
    }
    if target in EXTRA10_TARGETS:
        cfg["target_geometry"] = get_extra10_target_geometry(target)
    return cfg


def _run_tree_worker(job: dict[str, Any], tree_id: int) -> dict[str, Any]:
    global _BASE_POLICY, _SURROGATE_CACHE
    mods = _ensure_imports()
    cfg = Part1Config(**job["part1_cfg"])
    owner = f"{job['seed']}:{tree_id}"
    stream_seed = (job["seed"] * 1000003 + tree_id * 9176 + 100000) % (2**31 - 1)
    start = time.time()

    eval_dir = Path(job["evaluation"])
    (eval_dir / "trees").mkdir(parents=True, exist_ok=True)
    log_path = eval_dir / "trees" / f"{tree_id:04d}.log"

    scorer = None
    ledger = None
    try:
        random.seed(stream_seed)
        np.random.seed(stream_seed)
        torch.manual_seed(stream_seed)

        # Configure LoRA adapter (or disable for No-LoRA ablation)
        if cfg.use_lora:
            _BASE_POLICY.load_adapter(job["adapter_path"])
            for m in _BASE_POLICY.model.modules():
                if isinstance(m, mods["native"].LoRALinear):
                    m.enabled = True
        else:
            for m in _BASE_POLICY.model.modules():
                if isinstance(m, mods["native"].LoRALinear):
                    m.enabled = False

        s_key = f"{job['surrogate_path']}|{cfg.surrogate_mode}|{cfg.surrogate_quantile}|{cfg.surrogate_top_pct}"
        if s_key not in _SURROGATE_CACHE:
            surr = TransformedExtraTreesSurrogate.load(Path(job["surrogate_path"]), override_mode=cfg.surrogate_mode)
            surr.quantile = cfg.surrogate_quantile
            _SURROGATE_CACHE[s_key] = surr
        surrogate = _SURROGATE_CACHE[s_key]
        surrogate.cls_boost_kcal = cfg.surrogate_cls_boost_kcal

        prefix_doc = json.loads(Path(job["active_prefix_path"]).read_text(encoding="utf-8"))
        prefix_rows = prefix_doc["rows"]
        lib_idx = _library_index(tree_id)
        if lib_idx is not None and lib_idx < len(prefix_rows):
            prow = prefix_rows[lib_idx]
            root_tokens = list(prow["tokens"])
            cur_step = int(prow["cur_step"])
        else:
            root_tokens = [_BASE_POLICY.tokenizer.bos_token_id]
            cur_step = 0

        class _V2TrackingScorer(mods["shared"].SharedScorer):
            engine = None

            def trace_context(self):
                ctx = self.engine.current
                return {
                    "owner": self.owner,
                    "tree_id": tree_id,
                    "batch_id": ctx["batch_id"],
                    "node_id": ctx["node_id"],
                    "call_id": 0,
                    "kind": ctx["kind"],
                    "tokens": list(ctx["tokens"]),
                    "sentence": ctx["sentence"],
                    "has_eos": bool(ctx["has_eos"]),
                    "at_length_cap": bool(ctx["at_length_cap"]),
                    "selected_index": ctx.get("selected_index"),
                }

        scorer = _V2TrackingScorer(job["db"], job["scoring_config"], owner)
        ledger = CompactLedger(eval_dir / "proposals" / f"{tree_id:04d}.jsonl")
        engine = RolloutSelectorV2(
            cfg=cfg,
            target=job["target"],
            seed=job["seed"],
            tree_id=tree_id,
            surrogate=surrogate,
            score_decode_fn=mods["search_chemistry"].score_decode,
            partial_decode_fn=mods["codec"].partial,
            canonical_identity_fn=mods["scoring"].canonical_identity,
            ledger=ledger,
        )
        scorer.engine = engine

        state = mods["mcts"].MolecularProblemState(
            _BASE_POLICY.model,
            _BASE_POLICY.tokenizer,
            scorer,
            torch.tensor([root_tokens], dtype=torch.long),
            cur_step=cur_step,
            max_steps=cfg.max_split_depth,
        )
        c_param = cfg.c_schedule[tree_id % len(cfg.c_schedule)]
        mcts_cfg = mods["mcts"].MCTSConfig(
            search_time=cfg.tree_iterations,
            widening_mode="score_visits",
            mean_max_alpha=0.5,
            init_children=4,
            n_total_children=4,
            sibling_similarity_threshold=cfg.sibling_similarity_threshold,
            max_n_repeat=5,
            max_split_depth=max(1, cfg.max_split_depth - cur_step),
            c_param=c_param,
        )
        mcts_cfg.rollout_engine = engine
        tree = mods["mcts"].MCTS(state, mcts_cfg)
        tree.root = mods["mcts"].MonteCarloTreeSearchNode(state, tree.config, depth=0, node_id="root")

        with log_path.open("w", encoding="utf-8") as logf:
            import contextlib

            with contextlib.redirect_stdout(logf), contextlib.redirect_stderr(logf), torch.no_grad():
                try:
                    tree.run()
                except mods["morl_scoring"].DockingBudgetExhausted:
                    pass

        ledger.close()
        scorer.conn.close()
        scorer.local.close()
        return {
            "status": "completed",
            "tree": tree_id,
            "target": job["target"],
            "arm": cfg.arm_name,
            "elapsed_s": round(time.time() - start, 2),
        }
    except Exception as exc:
        err = repr(exc)
        traceback.print_exc()
        if ledger is not None:
            ledger.close()
        if scorer is not None:
            try:
                scorer.local.close()
            except Exception:
                pass
            try:
                scorer.conn.rollback()
                scorer.conn.close()
            except Exception:
                pass
        try:
            mods["shared"].release_failed_owner(job["db"], owner, err)
        except Exception:
            pass
        return {
            "status": "failed",
            "tree": tree_id,
            "target": job["target"],
            "arm": cfg.arm_name,
            "error": err,
            "elapsed_s": round(time.time() - start, 2),
        }


def run_benchmark5_experiment(
    output_root: Path,
    targets: list[str],
    seed: int = 42,
    arms: list[str] = ("baseline_v1", "part1_optimized_v2"),
    success_target: int = 3000,
    workers: int = 80,
    roots_per_job: int = 12,
    surrogate_mode: str = "hybrid_quantile_top5",
    seeds: list[int] | None = None,
) -> Path:
    def _lora_root_for_target(target: str) -> Path:
        return SERVER_EXTRA10_LORA_ROOT if target in EXTRA10_TARGETS else SERVER_BENCHMARK5_LORA_ROOT

    seed_list = [seed] if seeds is None else list(dict.fromkeys(seeds))
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if not seed_list:
        print("[Search] No seeds requested.")
        return output_root
    prep_dir = output_root / "prep_assets"
    prep_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Target-Aware Prefix pre-screening (1,000 ChEMBL37 scaffolds -> fast rigid QVina -> Top-12)
    need_ta_raw = any(a in ("part1_optimized_v2", "part1_full_v2") for a in arms)
    need_ta_le_hybrid = any(a == "part1_v2_le_hybrid" for a in arms)
    ta_prefix_paths: dict[str, Path] = {}
    ta_le_prefix_paths: dict[str, Path] = {}
    if need_ta_raw:
        scaf_json = prep_dir / "chembl37_top1000_scaffolds.json"
        print("[Prep 1/3] Extracting Top-1,000 frequent ChEMBL37 BRICS scaffolds (8..22 HA)...")
        scaffolds = extract_top_chembl37_scaffolds(
            SERVER_CHEMBL_TRAIN_DIR, SERVER_VOCAB, scaf_json, top_n=1000, workers=min(64, workers)
        )
        for target in targets:
            out_p = prep_dir / f"prefixes_target_aware_{target}.json"
            doc = build_target_aware_prefixes(target, scaffolds, out_p, workers=min(64, workers), rank_by="ds")
            md = doc["metadata"]
            if len(doc.get("rows", [])) < 12:
                raise RuntimeError(f"Target-Aware Prefix pre-screening failed for {target}: only {len(doc.get('rows', []))} prefixes")
            print(
                f"  Target-Aware Prefix (Raw DS) [{target}]: {md['n_docked_ok']}/{md['n_screened']} ok "
                f"in {md['elapsed_seconds']}s | Top12 best={md['top12_best_rigid_ds']:.2f}, mean={md['top12_mean_rigid_ds']:.2f}"
            )
            ta_prefix_paths[target] = out_p

    if need_ta_le_hybrid:
        scaf_le_json = prep_dir / "chembl37_top1000_scaffolds_ha9_15.json"
        print("[Prep 1b/3] Extracting Top-1,000 compact ChEMBL37 BRICS scaffolds (9..15 HA) for LE-ranked I-2...")
        scaffolds_le = extract_top_chembl37_scaffolds(
            SERVER_CHEMBL_TRAIN_DIR,
            SERVER_VOCAB,
            scaf_le_json,
            top_n=1000,
            min_heavy_atoms=9,
            max_heavy_atoms=15,
            workers=min(64, workers),
        )
        for target in targets:
            out_p = prep_dir / f"prefixes_target_aware_le15_{target}.json"
            doc = build_target_aware_prefixes(
                target,
                scaffolds_le,
                out_p,
                workers=min(64, workers),
                rank_by="le",
                max_docking_affinity=-6.0,
            )
            md = doc["metadata"]
            if len(doc.get("rows", [])) < 6:
                raise RuntimeError(f"LE Target-Aware Prefix pre-screening failed for {target}: only {len(doc.get('rows', []))} prefixes")
            print(
                f"  Target-Aware Prefix (LE<=15HA) [{target}]: {md['n_docked_ok']}/{md['n_screened']} ok "
                f"in {md['elapsed_seconds']}s | Top12 mean_LE={md.get('top12_mean_rigid_le', 0):.3f}, "
                f"mean_DS={md['top12_mean_rigid_ds']:.2f}, mean_HA={md.get('top12_mean_ha', 0):.1f}"
            )
            ta_le_prefix_paths[target] = out_p

    # Phase 2: Train transformed ExtraTrees surrogates (with 5-fold CV comparison) & own-training v1 prefixes
    print("[Prep 2/3] Preparing surrogates (Mean vs Quantile vs Top-5% Classifier vs Hybrid) & static prefixes...")
    surrogate_paths: dict[tuple[str, int], Path] = {}
    v1_prefix_paths: dict[tuple[str, int], Path] = {}
    compact_prefix_paths: dict[tuple[str, str, int], Path] = {}
    hybrid_prefix_paths: dict[tuple[str, int], Path] = {}
    arm_configs = {name: _config_for_arm(name, success_target, surrogate_mode) for name in arms}
    bos_prefix_path = prep_dir / "prefixes_bos_cold_start.json"
    if any(cfg.bos_cold_start_prefixes for cfg in arm_configs.values()) and not bos_prefix_path.exists():
        bos_prefix_path.write_text(json.dumps({"metadata": {"mode": "bos_cold_start"}, "rows": []}), encoding="utf-8")
    compact_groups: dict[tuple[float, int | None, float | None], list[str]] = {}
    for name, cfg in arm_configs.items():
        if cfg.compact_prefix_mw_max is not None and not cfg.bos_cold_start_prefixes:
            settings = (cfg.compact_prefix_mw_max, cfg.compact_prefix_max_ha, cfg.prefix_diversity_tanimoto)
            compact_groups.setdefault(settings, []).append(name)
    compact_labels = {(380.0, 16, None): "v21_compact", (355.0, 14, 0.55): "v22_compact_div"}
    needs_adapter = any(cfg.use_lora for cfg in arm_configs.values())
    cv_summary: dict[str, Any] = {}
    for target, s in product(targets, seed_list):
        train_dir = _lora_root_for_target(target) / target / str(s)
        if needs_adapter and not (train_dir / "adapter_group_0511.pt").exists():
            raise FileNotFoundError(f"Missing trained LoRA adapter: {train_dir / 'adapter_group_0511.pt'}")

        surr_path = prep_dir / f"surrogate_{target}_seed{s}.joblib"
        if not surr_path.exists():
            _, cv = train_surrogate_from_training_scores(
                train_dir / "scores.jsonl", surr_path, mode=surrogate_mode
            )
        else:
            cv = json.loads(surr_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
        surrogate_paths[target, s] = surr_path
        cv_key = target if len(seed_list) == 1 else f"{target}/seed{s}"
        cv_summary[cv_key] = cv
        print(
            f"  Surrogate CV [{cv_key}]: Top5-AUC mean={cv.get('cv_top5_roc_auc_mean_reg', 0):.3f} "
            f"| quantile={cv.get('cv_top5_roc_auc_quantile', 0):.3f} "
            f"| cls={cv.get('cv_top5_roc_auc_classifier', 0):.3f} "
            f"| hybrid={cv.get('cv_top5_roc_auc_hybrid', 0):.3f}"
        )

        for settings, names in compact_groups.items():
            mw_max, max_ha, diversity = settings
            label = compact_labels.get(settings, f"compact_mw{mw_max}_ha{max_ha}_div{diversity}")
            compact_p = prep_dir / f"prefixes_{label}_{target}_seed{s}.json"
            if compact_p.is_file():
                md = json.loads(compact_p.read_text(encoding="utf-8")).get("metadata") or {}
                cached_settings = (md.get("compact_mw_max"), md.get("compact_max_ha"), md.get("diversity_tanimoto"))
                if "compact_mw_max" in md and cached_settings != settings:
                    compact_p = prep_dir / f"mw{mw_max}_ha{max_ha}_div{diversity}" / compact_p.name
            if not compact_p.exists():
                build_own_training_static_prefixes(
                    train_dir, target, s, compact_p, compact_mw_max=mw_max,
                    compact_max_ha=max_ha, diversity_tanimoto=diversity,
                )
            for arm_name in names:
                compact_prefix_paths[arm_name, target, s] = compact_p
        if all(cfg.compact_prefix_mw_max is not None for cfg in arm_configs.values()):
            continue

        v1_p = prep_dir / f"prefixes_v1_{target}_seed{s}.json"
        v1_doc = build_own_training_static_prefixes(train_dir, target, s, v1_p)
        v1_prefix_paths[target, s] = v1_p

        if need_ta_le_hybrid:
            ta_doc = json.loads(ta_le_prefix_paths[target].read_text(encoding="utf-8"))
            hyb_p = prep_dir / f"prefixes_hybrid_le15_{target}_seed{s}.json"
            hdoc = build_hybrid_prefixes(ta_doc, v1_doc, hyb_p, n_ta=6, n_v1=6, total_k=12)
            print(
                f"  Hybrid Prefix 6+6 [{cv_key}]: {hdoc['metadata']['n_target_aware']} TA-LE + "
                f"{hdoc['metadata']['n_own_rl']} Own-RL -> {hyb_p.name}"
            )
            hybrid_prefix_paths[target, s] = hyb_p

    (prep_dir / "surrogate_cv_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")

    # Phase 3: Prepare jobs for all requested arms x targets x seeds
    mods = _ensure_imports()
    _preload_parent()

    jobs: list[dict[str, Any]] = []
    for arm_name in arms:
        cfg = arm_configs[arm_name]
        cutoffs = list(range(cfg.refresh_interval, cfg.success_target, cfg.refresh_interval))
        for target, s in product(targets, seed_list):
            run_dir = output_root / "runs" / arm_name / target / f"seed{s}"
            ev_dir = run_dir / "evaluation"
            db_path = ev_dir / "cache.sqlite"
            if (ev_dir / "summary.json").exists():
                print(f"[Skip] Already completed: {arm_name}/{target}/seed{s}")
                continue
            ev_dir.mkdir(parents=True, exist_ok=True)
            (ev_dir / "online_archives").mkdir(exist_ok=True)
            if db_path.exists():
                db_path.unlink()
            first_limit = cutoffs[0] if (cfg.dynamic_prefix_refresh_enabled and cutoffs) else cfg.success_target
            mods["shared"].initialize(str(db_path), cfg.success_target, cfg.docking_budget, first_limit)

            if cfg.bos_cold_start_prefixes:
                static_p = bos_prefix_path
            elif cfg.target_aware_prefix_enabled and cfg.target_aware_prefix_mode == "le_hybrid_6_6":
                static_p = hybrid_prefix_paths[target, s]
            elif cfg.target_aware_prefix_enabled:
                static_p = ta_prefix_paths[target]
            elif cfg.compact_prefix_mw_max is not None:
                static_p = compact_prefix_paths[arm_name, target, s]
            else:
                static_p = v1_prefix_paths[target, s]
            adapter_p = _lora_root_for_target(target) / target / str(s) / "adapter_group_0511.pt"

            jobs.append(
                {
                    "arm_name": arm_name,
                    "target": target,
                    "seed": s,
                    "part1_cfg": dataclasses.asdict(cfg),
                    "scoring_config": _build_scoring_config(target),
                    "adapter_path": str(adapter_p),
                    "surrogate_path": str(surrogate_paths[target, s]),
                    "static_prefix_path": str(static_p),
                    "active_prefix_path": str(static_p),
                    "run": str(run_dir),
                    "evaluation": str(ev_dir),
                    "db": str(db_path),
                    "cutoffs": cutoffs,
                    "next_tree": 0,
                    "active": 0,
                    "state": "evaluation",
                    "started": time.time(),
                }
            )

    return _run_search_jobs(output_root, jobs, workers, roots_per_job, success_target)


def _run_search_jobs(
    output_root: Path, jobs: list[dict[str, Any]], workers: int, roots_per_job: int, success_target: int,
) -> Path:
    """Run preloaded CPU jobs with shared success barriers and per-epoch prefix refresh."""
    mods = _ensure_imports()
    if not jobs:
        print("[Search] All requested jobs already completed.")
        return output_root

    print(f"[Search] Launching {len(jobs)} jobs in one fork pool with {workers} workers (roots_per_job={roots_per_job}, target={success_target} mols/job)...")
    ctx = mp.get_context("fork")
    pool = ctx.Pool(processes=workers, initializer=_worker_init, initargs=(2,))
    active: list[tuple[Any, dict[str, Any]]] = []
    rr = deque(range(len(jobs)))
    last_hb = 0.0

    try:
        while True:
            # Harvest finished trees
            for item in active[:]:
                handle, j = item
                if not handle.ready():
                    continue
                res = handle.get()
                active.remove(item)
                j["active"] -= 1
                with (Path(j["evaluation"]) / "trees.jsonl").open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(res) + "\n")
                if j.get("fail_on_tree_error") and res["status"] == "failed":
                    err_lower = str(res.get("error", "")).lower()
                    sqlite_lock = "database is locked" in err_lower
                    kv_overflow = (
                        "the size of tensor a" in err_lower
                        and "must match the size of tensor b" in err_lower
                    )
                    if (sqlite_lock or kv_overflow) and j.get("tree_retries", 0) < 30:
                        count = j["tree_retries"] = j.get("tree_retries", 0) + 1
                        reason = "Transient SQLite lock" if sqlite_lock else "Frozen-GPT KV-cache context overflow"
                        print(f"[Warn] {reason} (#{count}) on tree {res['tree']} in {j['evaluation']}; continuing", flush=True)
                        continue
                    raise RuntimeError(f"Tree {res['tree']} failed in {j['evaluation']}: {res['error']}")

            # Check epoch refresh barriers & completion
            for j in jobs:
                if j["state"] != "evaluation":
                    continue
                st = mods["shared"].snapshot(j["db"])
                gate = mods["shared"].gate_snapshot(j["db"])
                cfg = Part1Config(**j["part1_cfg"])

                terminal = (
                    st["docking_successes"] >= cfg.success_target
                    or st["docking_calls"] >= cfg.docking_budget
                    or j["next_tree"] >= cfg.max_tree_runs
                )
                if terminal and j["active"] == 0 and st["inflight"] == 0:
                    scores_out = Path(j["evaluation"]) / "scores.jsonl"
                    if not scores_out.exists():
                        mods["shared"].export(j["db"], str(scores_out))
                    summary = {
                        "status": "completed" if st["docking_successes"] >= cfg.success_target else "budget_exhausted",
                        "arm": j["arm_name"],
                        "target": j["target"],
                        "seed": j["seed"],
                        "elapsed_s": round(time.time() - j["started"], 2),
                        "trees_run": j["next_tree"],
                        "stats": st,
                        "part1_cfg": j["part1_cfg"],
                    }
                    (Path(j["evaluation"]) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                    j["state"] = "completed"
                    print(
                        f"[Completed] {j['arm_name']}/{j['target']} | successes={st['docking_successes']} "
                        f"calls={st['docking_calls']} trees={j['next_tree']} time={summary['elapsed_s']}s",
                        flush=True,
                    )
                    continue

                # Epoch prefix refresh barrier (every 600 unique molecules)
                if (
                    cfg.dynamic_prefix_refresh_enabled
                    and j["active"] == 0
                    and st["inflight"] == 0
                    and gate["success_limit"] < cfg.success_target
                    and st["docking_successes"] == gate["success_limit"]
                ):
                    cutoff = gate["success_limit"]
                    if cfg.dynamic_weight_schedule:
                        apply_budget_dynamic_schedule(cfg, cutoff)
                        j["part1_cfg"] = dataclasses.asdict(cfg)
                        print(
                            f"[DynamicSchedule] target={j['target']} seed={j['seed']} cutoff={cutoff} "
                            f"w=({cfg.weight_docking:.2f}, {cfg.weight_qed:.2f}, {cfg.weight_sa:.2f}) "
                            f"t1=({cfg.gate_tier1_qed_min:.2f}, {cfg.gate_tier1_sa_max:.1f}) "
                            f"mw_cap={cfg.mw_soft_cap}",
                            flush=True,
                        )
                    epoch = j["cutoffs"].index(cutoff) + 1
                    static_rows = json.loads(Path(j["static_prefix_path"]).read_text(encoding="utf-8"))["rows"]
                    arch_doc = build_dynamic_prefix_archive(
                        db_path=Path(j["db"]),
                        cutoff=cutoff,
                        epoch=epoch,
                        static_rows=static_rows,
                        tokenizer=_BASE_POLICY.tokenizer,
                        prefix_from_tokens_fn=mods["codec"].prefix_from_tokens,
                        strict_prefer=cfg.refresh_strict_prefer,
                        compact_mw_max=cfg.compact_prefix_mw_max,
                        compact_max_ha=cfg.compact_prefix_max_ha,
                        diversity_tanimoto=cfg.prefix_diversity_tanimoto,
                        prefix_min_qed=cfg.gate_tier2_qed_min,
                        prefix_max_sa=cfg.gate_tier2_sa_max,
                        prefix_max_clogp=cfg.polar_prefix_clogp_max,
                        prefix_min_tpsa=cfg.polar_prefix_tpsa_min,
                        prefix_min_hbd=cfg.polar_prefix_hbd_min,
                    )
                    arch_path = Path(j["evaluation"]) / "online_archives" / f"cutoff_{cutoff:04d}.json"
                    arch_path.write_text(json.dumps(arch_doc, indent=2, ensure_ascii=False), encoding="utf-8")
                    j["active_prefix_path"] = str(arch_path)

                    limits = j["cutoffs"] + [cfg.success_target]
                    new_limit = limits[limits.index(cutoff) + 1]
                    mods["shared"].advance_epoch(j["db"], gate["epoch"], cutoff, new_limit, 0)

            # Dispatch new MCTS trees round-robin
            idle_checks = 0
            while len(active) < workers and idle_checks < len(jobs):
                idx = rr.popleft()
                rr.append(idx)
                j = jobs[idx]
                cfg = Part1Config(**j["part1_cfg"])
                if j["state"] != "evaluation" or j["active"] >= roots_per_job:
                    idle_checks += 1
                    continue
                st = mods["shared"].snapshot(j["db"])
                gate = mods["shared"].gate_snapshot(j["db"])
                if (
                    st["docking_successes"] + st["inflight"] >= gate["success_limit"]
                    or st["docking_calls"] >= cfg.docking_budget
                    or j["next_tree"] >= cfg.max_tree_runs
                ):
                    idle_checks += 1
                    continue
                tree_id = j["next_tree"]
                j["next_tree"] += 1
                j["active"] += 1
                dispatched = copy.deepcopy(j)
                active.append((pool.apply_async(_run_tree_worker, (dispatched, tree_id)), j))
                idle_checks = 0

            if time.time() - last_hb >= 30.0:
                prog = []
                for j in jobs:
                    st = mods["shared"].snapshot(j["db"])
                    prog.append(f"{j['arm_name'][:3]}/{j['target']}/s{j['seed']}:{st['docking_successes']}/{j['part1_cfg']['success_target']}")
                print(f"[Heartbeat] active={len(active)} | " + " ".join(prog), flush=True)
                last_hb = time.time()

            if all(j["state"] == "completed" for j in jobs):
                break
            time.sleep(0.5)
    except BaseException:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()

    return output_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part I search on Benchmark5 (default) or Extra10 targets.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="*", default=BENCHMARK5_TARGETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="*", type=int, help="Seeds to run in one fork pool (overrides --seed).")
    parser.add_argument("--arms", nargs="*", default=["baseline_v1", "part1_optimized_v2"])
    parser.add_argument("--success-target", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=80)
    parser.add_argument("--roots-per-job", type=int, default=12)
    parser.add_argument("--surrogate-mode", default="hybrid_quantile_top5")
    args = parser.parse_args()

    run_benchmark5_experiment(
        output_root=args.output_root,
        targets=args.targets,
        seed=args.seed,
        seeds=args.seeds,
        arms=args.arms,
        success_target=args.success_target,
        workers=args.workers,
        roots_per_job=args.roots_per_job,
        surrogate_mode=args.surrogate_mode,
    )


if __name__ == "__main__":
    main()
