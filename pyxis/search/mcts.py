"""Part I MCTS RolloutSelector & Dynamic Prefix Archive helpers (cleanly isolated from frozen KG1)."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import sqlite3
import time
from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

from pyxis.config import Part1Config, STANDARD_QED_MIN, STANDARD_SA_MAX, STRICT_QED_MIN, STRICT_SA_MAX
from pyxis.search.delayed_utility import (
    _mol_from_smiles,
    _resolve_mw,
    _resolve_polar_props,
    compute_penalty_scale,
    count_prefix_heavy_atoms,
    delayed_mcts_utility,
)
from pyxis.search.surrogate import TransformedExtraTreesSurrogate


_DIVERSITY_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _morgan_fp(smiles: str | None) -> DataStructs.ExplicitBitVect | None:
    mol = _mol_from_smiles(smiles)
    return _DIVERSITY_MORGAN.GetFingerprint(mol) if mol is not None else None


def _meets_polar_bounds(
    props: tuple[float, float, int] | None,
    max_clogp: float | None, min_tpsa: float | None, min_hbd: int | None,
) -> bool:
    if props is None:
        return False
    clogp, tpsa, hbd = props
    return (
        (max_clogp is None or clogp <= max_clogp)
        and (min_tpsa is None or tpsa >= min_tpsa)
        and (min_hbd is None or hbd >= min_hbd)
    )


def json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def selection_seed(target: str, seed: int, tree_id: int, arm_name: str) -> int:
    text = f"V2-sel|{arm_name}|{target}|{seed}|{tree_id}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


class CompactLedger:
    """Lightweight JSONL logger for proposals, selections, and score returns."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("w", encoding="utf-8")

    def write(self, event: str, **payload: Any) -> None:
        row = {"event": event, "time_unix": time.time(), **payload}
        self.stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    def close(self) -> None:
        if not self.stream.closed:
            self.stream.flush()
            self.stream.close()


class RolloutSelectorV2:
    """Drop-in MCTS rollout_engine supporting Delayed QED/SA Penalty, SurrogateV2, and configurable epsilon."""

    def __init__(
        self,
        cfg: Part1Config,
        target: str,
        seed: int,
        tree_id: int,
        surrogate: TransformedExtraTreesSurrogate,
        score_decode_fn,
        partial_decode_fn,
        canonical_identity_fn,
        ledger: CompactLedger | None = None,
    ) -> None:
        self.cfg = cfg
        self.target = target
        self.seed = seed
        self.tree_id = tree_id
        self.surrogate = surrogate
        self.score_decode = score_decode_fn
        self.partial_decode = partial_decode_fn
        self.canonical_identity = canonical_identity_fn
        self.ledger = ledger
        self.rng = random.Random(selection_seed(target, seed, tree_id, cfg.arm_name))
        self.batch_count = 0
        self.generation_count = 0
        self.current: dict[str, Any] | None = None
        self.action_context = None
        self._recent_fps: deque[DataStructs.ExplicitBitVect] = deque(maxlen=256)

    def action_event(self, event: str, **payload: Any) -> None:
        # No-op hook required by frozen MCTS node expansion instrumentation.
        return

    def generation(self, state, original, parameters):
        self.generation_count += 1
        return original()

    def _node_context(self, node, is_terminal: bool) -> tuple[int, int, float]:
        cur_step = int(getattr(node.state, "cur_step", node.depth))
        prefix_ha = 0
        try:
            _, partial_smi = self.partial_decode(node.state.cur_sentence)
            prefix_ha = count_prefix_heavy_atoms(partial_smi)
        except Exception:
            prefix_ha = 0
        lam = compute_penalty_scale(cur_step, prefix_ha, is_terminal, self.cfg)
        return cur_step, prefix_ha, lam

    def choose(
        self,
        predictions: list[dict[str, Any]],
        cur_step: int,
        prefix_heavy_atoms: int,
        is_terminal: bool,
    ) -> tuple[int, str, float, list[float]]:
        if self.cfg.feasible_rollout_gating:
            return self._choose_feasible_rollout(predictions, cur_step, prefix_heavy_atoms)

        utilities: list[float] = []
        candidate_fps = {}
        for index, p in enumerate(predictions):
            if p["status"] != "ok" or p.get("predicted_docking_affinity") is None:
                utilities.append(float(self.cfg.failed_reward))
                continue
            ds = float(p["predicted_docking_affinity"])
            rec = {
                "status": "ok",
                "activity": -ds,
                "qed": float(p["qed"]),
                "sa_raw": float(p["sa_raw"]),
                "smiles": p.get("smiles") or p.get("canonical"),
                "mw": p.get("mw"),
            }
            utility = delayed_mcts_utility(
                rec,
                self.cfg,
                cur_step=cur_step,
                prefix_heavy_atoms=prefix_heavy_atoms,
                is_terminal=is_terminal,
            )
            if self.cfg.online_diversity_bonus > 0:
                fp = _morgan_fp(rec["smiles"])
                if fp is not None:
                    candidate_fps[index] = fp
                    max_sim = max(DataStructs.BulkTanimotoSimilarity(fp, self._recent_fps), default=0.0)
                    utility += self.cfg.online_diversity_bonus * (1.0 - max_sim)
            utilities.append(utility)

        draw = self.rng.random()
        if all(p["status"] != "ok" for p in predictions):
            index, branch = 0, "all_invalid"
        elif draw < self.cfg.epsilon:
            index, branch = self.rng.randrange(len(predictions)), "exploration"
        else:
            index, branch = max(range(len(utilities)), key=lambda i: utilities[i]), "exploitation"
        if index in candidate_fps:
            self._recent_fps.append(candidate_fps[index])
        return index, branch, draw, utilities

    def _choose_feasible_rollout(
        self, predictions: list[dict[str, Any]], cur_step: int, prefix_heavy_atoms: int,
    ) -> tuple[int, str, float, list[float]]:
        draw = self.rng.random()
        valid_idx = [
            i for i, p in enumerate(predictions)
            if p["status"] == "ok" and p.get("predicted_docking_affinity") is not None
        ]
        utilities = [float(self.cfg.failed_reward)] * len(predictions)
        if not valid_idx:
            return 0, "all_invalid", draw, utilities

        candidate_fps = {}
        div_bonuses = {}
        if self.cfg.online_diversity_bonus > 0:
            for i in valid_idx:
                p = predictions[i]
                fp = _morgan_fp(p.get("smiles") or p.get("canonical"))
                if fp is not None:
                    candidate_fps[i] = fp
                    max_sim = max(DataStructs.BulkTanimotoSimilarity(fp, self._recent_fps), default=0.0)
                    div_bonuses[i] = self.cfg.online_diversity_bonus * (1.0 - max_sim)

        polar_props = {}
        if self.cfg.polar_gates_enabled:
            for i in valid_idx:
                p = predictions[i]
                polar_props[i] = _resolve_polar_props(p.get("smiles") or p.get("canonical"))

        tier1 = [
            i for i in valid_idx
            if float(predictions[i]["qed"]) > self.cfg.gate_tier1_qed_min
            and float(predictions[i]["sa_raw"]) < self.cfg.gate_tier1_sa_max
            and (not polar_props or _meets_polar_bounds(
                polar_props[i], self.cfg.gate_tier1_clogp_max, self.cfg.gate_tier1_tpsa_min, self.cfg.gate_tier1_hbd_min,
            ))
        ]
        tier2 = [
            i for i in valid_idx
            if float(predictions[i]["qed"]) > self.cfg.gate_tier2_qed_min
            and float(predictions[i]["sa_raw"]) < self.cfg.gate_tier2_sa_max
            and (not polar_props or _meets_polar_bounds(
                polar_props[i], self.cfg.gate_tier2_clogp_max, self.cfg.gate_tier2_tpsa_min, self.cfg.gate_tier2_hbd_min,
            ))
        ]
        active = tier1 or tier2 or valid_idx
        for i in active:
            p = predictions[i]
            activity = -float(p["predicted_docking_affinity"])
            if tier1 or tier2:
                dock_u = min(1.0, max(0.0, activity / self.cfg.activity_scale))
                utility = dock_u
                if not tier1:
                    qed_u = min(1.0, max(0.0, float(p["qed"])))
                    sa_u = min(1.0, max(0.0, (10.0 - float(p["sa_raw"])) / 9.0))
                    utility = (
                        self.cfg.weight_docking * dock_u
                        + self.cfg.weight_qed * qed_u
                        + self.cfg.weight_sa * sa_u
                    )
            else:
                utility = delayed_mcts_utility(
                    {
                        "status": "ok",
                        "activity": activity,
                        "qed": float(p["qed"]),
                        "sa_raw": float(p["sa_raw"]),
                        "smiles": p.get("smiles") or p.get("canonical"),
                        "mw": p.get("mw"),
                        **({"_polar_props": polar_props[i]} if polar_props else {}),
                    },
                    self.cfg,
                    cur_step=cur_step,
                    prefix_heavy_atoms=prefix_heavy_atoms,
                    is_terminal=True,
                )
            utilities[i] = utility + div_bonuses.get(i, 0.0)

        if draw < self.cfg.epsilon:
            index, branch = self.rng.choice(active), "exploration"
        else:
            index, branch = max(active, key=lambda i: utilities[i]), "exploitation"
        if index in candidate_fps:
            self._recent_fps.append(candidate_fps[index])
        return index, branch, draw, utilities

    def _compute_real_reward(
        self,
        node,
        smiles: str | None,
        cur_step: int,
        prefix_ha: int,
        is_terminal: bool,
    ) -> tuple[tuple[float, float, float], float, dict[str, Any]]:
        record = node.state.predictor.score(smiles)
        if record.get("status") != "ok":
            val = float(self.cfg.failed_reward)
            return (-1.0, float(record.get("qed") or 0.0), float(record.get("sa_desirability") or 0.0)), val, record
        reward_record = record
        if not record.get("smiles") and (
            self.cfg.mw_soft_cap is not None or self.cfg.le_bonus_weight > 0
            or self.cfg.polar_gates_enabled or self.cfg.polar_penalties_enabled
        ):
            reward_record = {**record, "smiles": smiles}
        val = delayed_mcts_utility(
            reward_record,
            self.cfg,
            cur_step=cur_step,
            prefix_heavy_atoms=prefix_ha,
            is_terminal=is_terminal,
        )
        return (
            (float(record["activity"]), float(record["qed"]), float(record["sa_desirability"])),
            float(val),
            record,
        )

    def rollout(self, node, decode_fn):
        bid = self.batch_count
        self.batch_count += 1
        prefix_tokens = node.state.cur_molecule[0].tolist()
        cur_step, prefix_ha, lam = self._node_context(node, is_terminal=False)
        self.current = {"batch_id": bid, "node_id": node.node_id, "kind": "rollout"}

        proposals: list[dict[str, Any]] = []
        try:
            for index in range(self.cfg.proposal_count):
                tokens, sentence, eos = node.state.generate_fragment(
                    cur_molecule=node.state.cur_molecule,
                    max_seq_len=1024,
                    temperature=1.0,
                    top_k=None,
                    stream=False,
                    rp=1.0,
                    kv_cache=True,
                    is_simulation=True,
                )
                tokens = list(tokens)
                _, smiles = self.score_decode(sentence, True)
                ident = self.canonical_identity(smiles)
                proposals.append(
                    {
                        "index": index,
                        "tokens": tokens,
                        "sentence": sentence,
                        "smiles": smiles,
                        "has_eos": bool(eos),
                        "at_length_cap": (not bool(eos)) and len(tokens) >= 1024,
                        **ident,
                    }
                )

            predictions = self.surrogate.predict_candidates([p["smiles"] for p in proposals])
            if (
                self.cfg.mw_soft_cap is not None
                or self.cfg.le_bonus_weight > 0
                or self.cfg.online_diversity_bonus > 0
                or self.cfg.polar_gates_enabled
                or self.cfg.polar_penalties_enabled
            ):
                # Preserve a surrogate's own SMILES annotation while scoring the exact proposal.
                predictions = [p.copy() if p.get("smiles") else p for p in predictions]
                for prediction, proposal in zip(predictions, proposals):
                    prediction["smiles"] = proposal["smiles"]
            index, branch, draw, utilities = self.choose(
                predictions, cur_step, prefix_ha, is_terminal=bool(self.cfg.rollout_selection_full_lambda)
            )
            chosen = proposals[index]
            self.current.update(
                selected_index=index,
                tokens=chosen["tokens"],
                sentence=chosen["sentence"],
                has_eos=bool(node.state.tokenizer.eos_token_id in chosen["tokens"]),
                at_length_cap=(node.state.tokenizer.eos_token_id not in chosen["tokens"]) and len(chosen["tokens"]) >= 1024,
            )

            if self.ledger is not None:
                self.ledger.write(
                    "selection",
                    batch_id=bid,
                    node_id=node.node_id,
                    cur_step=cur_step,
                    prefix_heavy_atoms=prefix_ha,
                    penalty_scale=1.0 if self.cfg.rollout_selection_full_lambda else lam,
                    selected_index=index,
                    branch=branch,
                    draw=draw,
                    predictions=predictions,
                    utilities=utilities,
                )

            (rv, rq, rs), value, record = self._compute_real_reward(
                node, chosen["smiles"], cur_step, prefix_ha, is_terminal=False
            )
            if self.ledger is not None:
                self.ledger.write(
                    "score_return",
                    batch_id=bid,
                    node_id=node.node_id,
                    cur_step=cur_step,
                    penalty_scale=lam,
                    mcts_reward=value,
                    record={
                        k: record.get(k)
                        for k in ("status", "smiles", "docking_affinity", "qed", "sa_raw", "activity")
                    },
                )
            return ((rv, rq, rs), value, chosen["smiles"], chosen["sentence"])
        finally:
            self.current = None

    def terminal(self, node, original):
        bid = self.batch_count
        self.batch_count += 1
        tokens = node.state.cur_molecule[0].tolist()
        cur_step, prefix_ha, lam = self._node_context(node, is_terminal=True)
        self.current = {
            "batch_id": bid,
            "node_id": node.node_id,
            "kind": "terminal",
            "selected_index": None,
            "tokens": tokens,
            "sentence": node.state.cur_sentence,
            "has_eos": bool(node.state.tokenizer.eos_token_id in tokens),
            "at_length_cap": (node.state.tokenizer.eos_token_id not in tokens) and len(tokens) >= 1024,
        }
        try:
            _, smiles = self.score_decode(node.state.cur_sentence, True)
            (rv, rq, rs), value, record = self._compute_real_reward(
                node, smiles, cur_step, prefix_ha, is_terminal=True
            )
            if self.ledger is not None:
                self.ledger.write(
                    "score_return",
                    batch_id=bid,
                    node_id=node.node_id,
                    cur_step=cur_step,
                    penalty_scale=lam,
                    mcts_reward=value,
                    record={
                        k: record.get(k)
                        for k in ("status", "smiles", "docking_affinity", "qed", "sa_raw", "activity")
                    },
                )
            return ((rv, rq, rs), value, smiles, node.state.cur_sentence)
        finally:
            self.current = None


def prefix_mother_score(
    ds: float, smiles: str, qed: float, sa: float, compact_mw_max: float | None, strict_prefer: bool = False,
) -> float:
    """Lower scores give a mother higher priority for prefix extraction."""
    is_strict = qed > STRICT_QED_MIN and sa < STRICT_SA_MAX
    if compact_mw_max is None:
        return ds - (0.6 if strict_prefer and is_strict else 0.0)
    mw = _resolve_mw({"smiles": smiles})
    if is_strict:
        ds -= 1.8 if mw is not None and mw <= compact_mw_max else 0.9
    if mw is not None:
        ds += 0.015 * max(0.0, mw - compact_mw_max)
    return ds


def select_prefix_rows(
    candidates: Iterable[dict[str, Any]],
    compact_max_ha: int | None = None,
    diversity_tanimoto: float | None = None,
) -> list[dict[str, Any]]:
    """Choose up to 12 distinct prefixes, deferring oversized or similar candidates in rank order."""
    chosen = []
    seen_tokens: set[tuple[int, ...]] = set()
    seen_chem: set[str] = set()
    chosen_fps = []
    deferred = []
    for rows, max_ha, similarity_limit in ((candidates, compact_max_ha, diversity_tanimoto), (deferred, None, None)):
        for row in rows:
            try:
                tokens = tuple(row["tokens"])
                cp = row["canonical_prefix"]
                if tokens in seen_tokens or cp in seen_chem:
                    continue
            except (KeyError, TypeError):
                continue
            if max_ha is not None:
                ha = row.get("heavy_atoms")
                if not isinstance(ha, int):
                    ha = count_prefix_heavy_atoms(cp)
                if ha <= 0:
                    continue
                if ha > max_ha:
                    deferred.append(row)
                    continue
            if similarity_limit is not None:
                mother = row.get("mother")
                if isinstance(mother, dict):
                    mother = mother.get("canonical")
                fp = _morgan_fp(row.get("mother_canonical") or mother)
                if fp is None:
                    fp = _morgan_fp(cp)
                if fp is None or any(
                    sim >= similarity_limit for sim in DataStructs.BulkTanimotoSimilarity(fp, chosen_fps)
                ):
                    deferred.append(row)
                    continue
                chosen_fps.append(fp)
            chosen.append({**row, "library_index": len(chosen)})
            seen_tokens.add(tokens)
            seen_chem.add(cp)
            if len(chosen) == 12:
                return chosen
    return chosen


def build_dynamic_prefix_archive(
    db_path: Path,
    cutoff: int,
    epoch: int,
    static_rows: list[dict[str, Any]],
    tokenizer,
    prefix_from_tokens_fn,
    strict_prefer: bool = True,
    compact_mw_max: float | None = None,
    compact_max_ha: int | None = None,
    diversity_tanimoto: float | None = None,
    prefix_min_qed: float = STANDARD_QED_MIN,
    prefix_max_sa: float = STANDARD_SA_MAX,
    prefix_max_clogp: float | None = None,
    prefix_min_tpsa: float | None = None,
    prefix_min_hbd: int | None = None,
) -> dict[str, Any]:
    """Build next-epoch 12-prefix archive from unique successful pool molecules up to `cutoff`."""
    conn = sqlite3.connect(str(db_path), timeout=60)
    try:
        rows = conn.execute(
            "SELECT s.key, s.success_index, s.owner, s.record, t.trace_json "
            "FROM scores s JOIN successful_traces t ON s.key = t.key "
            "WHERE s.success_index IS NOT NULL AND s.success_index <= ? "
            "ORDER BY s.success_index",
            (cutoff,),
        ).fetchall()
    finally:
        conn.close()

    polar_bounds = (prefix_max_clogp, prefix_min_tpsa, prefix_min_hbd)
    prefer_polar = any(bound is not None for bound in polar_bounds)
    eligible = []
    for key, sidx, owner, raw_rec, raw_tr in rows:
        rec = json.loads(raw_rec)
        tr = json.loads(raw_tr)
        if rec.get("status") != "ok":
            continue
        q = float(rec.get("qed") or 0.0)
        sa = float(rec.get("sa_raw") or 10.0)
        ds = float(rec.get("docking_affinity") or 0.0)
        toks = tr.get("tokens") or []
        if not (q > prefix_min_qed and sa < prefix_max_sa):
            continue
        if not toks or toks[-1] != tokenizer.eos_token_id or tr.get("at_length_cap"):
            continue
        rank_key = (prefix_mother_score(ds, key, q, sa, compact_mw_max, strict_prefer), -q, key)
        if prefer_polar:
            compliant = _meets_polar_bounds(_resolve_polar_props(key), *polar_bounds)
            rank_key = (0 if compliant else 1, *rank_key)
        eligible.append((rank_key, key, sidx, owner, rec, tr))

    eligible.sort(key=lambda x: x[0])

    def candidates() -> Iterator[dict[str, Any]]:
        for rank, (_, key, sidx, owner, rec, tr) in enumerate(eligible):
            try:
                row = prefix_from_tokens_fn(tr["tokens"], tokenizer)
                yield {
                    **row,
                    "canonical_prefix": row["canonical"],
                    "source_kind": "online_current_pool",
                    "tokens_sha256": json_digest(row["tokens"]),
                    "mother": {"canonical": key, "score": rec, "online_rank": rank},
                    "source": {"owner": owner, "success_index": sidx, "archive_cutoff": cutoff},
                }
            except Exception:
                continue
        for row in static_rows:
            yield {**copy.deepcopy(row), "source_kind": "static_training_fallback"}

    return {
        "epoch": epoch,
        "cutoff": cutoff,
        "n_eligible": len(eligible),
        "rows": select_prefix_rows(candidates(), compact_max_ha, diversity_tanimoto),
    }


RolloutSelector = RolloutSelectorV2
