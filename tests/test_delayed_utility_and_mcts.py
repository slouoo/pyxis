"""Regression tests for delayed rewards, prefix archives, MCTS and surrogate scoring."""
from __future__ import annotations

import json
import math
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


from pyxis.config import (
    make_baseline_v1_config, make_part1_v2_config, make_part1_v2_le_hybrid_config, make_part1_v21_compact_mw_config,
)
from pyxis.search.delayed_utility import (
    compute_penalty_scale,
    count_prefix_heavy_atoms,
    delayed_mcts_utility,
)
from evaluation.evaluate_benchmark5 import evaluate_pool_benchmark5, plot_part1_comparison
from pyxis.search.mcts import RolloutSelectorV2, build_dynamic_prefix_archive
from pyxis.search.runner import _config_for_arm, build_own_training_static_prefixes
from pyxis.search.surrogate import TransformedExtraTreesSurrogate, featurize_smiles_2057
from pyxis.search.prefix_pool import build_hybrid_prefixes, cap_open_ports_with_h


def test_existing_arm_rewards() -> None:
    dock = 10.5 / 15.0
    modes = {
        "baseline_v1": (False, "raw_ds", "mean"),
        "part1_delayed_surrogate": (False, "raw_ds", "quantile"),
        "part1_full_v2": (True, "raw_ds", "quantile"),
        "part1_v2_le_hybrid": (True, "le_hybrid_6_6", "quantile"),
    }
    for arm, expected_modes in modes.items():
        cfg = _config_for_arm(arm, 3000, "quantile")
        assert cfg.arm_name == arm
        assert (cfg.target_aware_prefix_enabled, cfg.target_aware_prefix_mode, cfg.surrogate_mode) == expected_modes
        assert cfg.mw_soft_cap is None and cfg.compact_prefix_mw_max is None and cfg.compact_prefix_max_ha is None
        assert cfg.mw_penalty_slope == cfg.strict_shortfall_weight == 0.0
        for qed, sa in ((0.82, 2.2), (0.55, 2.6), (0.4, 6.0)):
            rec = {"status": "ok", "activity": 10.5, "qed": qed, "sa_raw": sa, "mw": 460.0}
            if qed > 0.5 and sa < 5.0:
                legacy = dock
                mature = 0.75 * dock + 0.20 * qed + 0.05 * ((10.0 - sa) / 9.0)
                if qed > 0.7 and sa < 3.0:
                    mature += 0.06
            else:
                legacy = mature = -0.05 - 0.50 * ((0.5 - qed) / 0.5 + (sa - 5.0) / 5.0)
            early = 0.95 * dock + 0.05 * mature
            assert delayed_mcts_utility(rec, cfg, cur_step=4) == (legacy if arm == "baseline_v1" else mature)
            assert delayed_mcts_utility(rec, cfg, cur_step=1) == (legacy if arm == "baseline_v1" else early)


def test_compact_mw_ranking_and_exploration() -> None:
    cfg = make_part1_v21_compact_mw_config(80, "quantile")
    assert _config_for_arm("part1_v21_compact_mw", 80, "quantile") == cfg
    assert (cfg.success_target, cfg.docking_budget, cfg.surrogate_mode) == (80, 100, "quantile")
    assert (cfg.compact_prefix_mw_max, cfg.compact_prefix_max_ha, cfg.proposal_count, cfg.epsilon, cfg.max_split_depth) == (
        380.0, 16, 6, 0.18, 8,
    )
    compact = {"status": "ok", "activity": 10.5, "qed": 0.82, "sa_raw": 2.2, "mw": 340.0}
    oversized = {**compact, "qed": 0.55, "sa_raw": 2.6, "mw": 460.0}
    dock = 10.5 / 15.0
    expected_compact = 0.60 * dock + 0.32 * 0.82 + 0.08 * (7.8 / 9) + 0.22
    expected_oversized = 0.60 * dock + 0.32 * 0.55 + 0.08 * (7.4 / 9) - 0.28 * (0.7 - 0.55) / 0.7 - 0.35
    mature = [delayed_mcts_utility(r, cfg, cur_step=4, prefix_heavy_atoms=18) for r in (compact, oversized)]
    assert mature[0] > mature[1]
    np.testing.assert_allclose(mature, [expected_compact, expected_oversized])
    early = [delayed_mcts_utility(r, cfg, cur_step=1, prefix_heavy_atoms=18) for r in (compact, oversized)]
    np.testing.assert_allclose(early, [0.95 * dock + 0.05 * score for score in mature])
    assert delayed_mcts_utility({**oversized, "activity": 12.0}, cfg, cur_step=1) > early[0]
    assert delayed_mcts_utility(oversized, cfg, cur_step=1, is_terminal=True) == mature[1]

    # Exercise each penalty independently of the compact/oversized comparison.
    assert math.isclose(delayed_mcts_utility({**compact, "mw": 400}, cfg), mature[0] - 0.0045 * 30)
    assert delayed_mcts_utility({**compact, "mw": None, "smiles": "invalid"}, cfg) == mature[0]
    assert delayed_mcts_utility({**compact, "smiles": "C" * 33}, cfg) == mature[0]
    assert delayed_mcts_utility({**oversized, "mw": float("nan"), "smiles": "C" * 33}, cfg) == mature[1]
    sa_shortfall = {**compact, "qed": 0.7, "sa_raw": 4.0}
    unpenalized = delayed_mcts_utility(sa_shortfall, replace(cfg, strict_shortfall_weight=0.0))
    assert math.isclose(delayed_mcts_utility(sa_shortfall, cfg), unpenalized - 0.28 / 7)
    infeasible = {**oversized, "qed": 0.4}
    assert math.isclose(delayed_mcts_utility(infeasible, cfg), -0.05 - 0.50 * 0.2 - 0.35)
    assert delayed_mcts_utility(infeasible, replace(cfg, no_pareto_mode=True)) == dock
    assert delayed_mcts_utility(oversized, replace(cfg, delayed_penalty_enabled=False)) == dock


def test_rollout_uses_proposal_smiles_for_mw() -> None:
    cfg = replace(make_part1_v21_compact_mw_config(), proposal_count=2, epsilon=0.0)
    oversized, compact = "C" * 33, "CCO"
    prediction = {"status": "ok", "predicted_docking_affinity": -10.5, "qed": 0.82, "sa_raw": 2.2}
    surrogate = Mock()
    predictions = [prediction.copy(), {**prediction, "smiles": "OCC"}]
    surrogate.predict_candidates.return_value = predictions
    state = SimpleNamespace(
        cur_molecule=np.array([[1]]), cur_sentence="C" * 18, cur_step=4,
        tokenizer=SimpleNamespace(eos_token_id=9),
        generate_fragment=Mock(side_effect=[([1, 9], smi, True) for smi in (oversized, compact)]),
        predictor=Mock(),
    )
    state.predictor.score.return_value = {**prediction, "activity": 10.5, "sa_desirability": 0.8}
    selector = RolloutSelectorV2(
        cfg, "parp1", 42, 0, surrogate, score_decode_fn=lambda s, done: (None, s),
        partial_decode_fn=lambda s: (None, s), canonical_identity_fn=lambda s: {},
    )
    node = SimpleNamespace(state=state, depth=4, node_id="root")
    _, compact_reward, selected, _ = selector.rollout(node, None)
    surrogate.predict_candidates.assert_called_once_with([oversized, compact])
    assert [p["smiles"] for p in predictions] == [oversized, "OCC"]
    state.predictor.score.assert_called_once_with(compact)
    assert selected == compact
    _, oversized_reward, raw_record = selector._compute_real_reward(node, oversized, 4, 18, False)
    assert math.isclose(compact_reward - oversized_reward, 0.35)
    assert "smiles" not in raw_record


def test_compact_static_prefixes() -> None:
    # The compact strict mother ranks 13th by docking. The first elite is strict but oversized.
    mothers = ["C" * 33, *("C" * n for n in range(2, 13)), "C" * 24]
    trajectories = []
    for i, smi in enumerate(mothers, start=1):
        rec = {
            "status": "ok", "smiles": smi, "qed": 0.82 if i in (1, 13) else 0.55,
            "sa_raw": 2.2, "docking_affinity": -6.0 if i == 13 else -12 + i / 10,
        }
        trajectories.append({"record": rec, "trajectory": {"tokens": [i, 99], "termination": "eos"}})

    def decode(tokens, tokenizer):
        i = tokens[0]
        ha = 17 if i == 2 else i
        return {"canonical": "C" * ha + "[*:1]", "tokens": [i], "cur_step": 1}

    mods = {"native": SimpleNamespace(NativeTokenizer=Mock()), "codec": SimpleNamespace(prefix_from_tokens=decode)}
    with tempfile.TemporaryDirectory() as tmp, patch("pyxis.search.runner._ensure_imports", return_value=mods):
        root = Path(tmp)
        (root / "trajectories.jsonl").write_text("\n".join(map(json.dumps, trajectories)), encoding="utf-8")
        (root / "scores.jsonl").write_text("\n".join(json.dumps(t["record"]) for t in trajectories), encoding="utf-8")
        v1_path = root / "prefixes_v1_parp1_seed42.json"
        legacy = build_own_training_static_prefixes(root, "parp1", 42, v1_path)
        v1_bytes = v1_path.read_bytes()
        assert [r["mother"] for r in legacy["rows"]] == mothers[:12]
        compact = build_own_training_static_prefixes(
            root, "parp1", 42, root / "prefixes_v21_compact_parp1_seed42.json", compact_mw_max=380, compact_max_ha=16,
        )
        assert [r["mother"] for r in compact["rows"]] == [mothers[12], *mothers[2:4], mothers[0], *mothers[4:12]]
        assert compact["rows"][0]["mother_score"]["docking_affinity"] == trajectories[12]["record"]["docking_affinity"]
        assert [r["library_index"] for r in compact["rows"]] == list(range(12))
        fallback = build_own_training_static_prefixes(root, "parp1", 42, root / "no_compact_mothers.json", 1.0)
        assert fallback["rows"] == legacy["rows"]
        assert v1_path.read_bytes() == v1_bytes


def test_compact_dynamic_prefix_archive() -> None:
    # Mother SMILES, QED, docking affinity, and decoded prefix heavy-atom count.
    entries = [
        ("C" * 24, 0.82, -9.0, 16), ("C" * 33, 0.82, -10.6, 2),
        ("C" * 20, 0.55, -10.4, 3), ("C" * 25, 0.82, -12.0, 17),
        ("C" * 19, 0.55, -10.15, 5), ("C" * 21, 0.55, -9.3, 6),
    ]

    def decode(tokens, tokenizer):
        i = tokens[0]
        return {"canonical": "C" * entries[i - 1][3] + "[*:1]", "tokens": [i], "cur_step": 1}

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "cache.sqlite"
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE scores (key TEXT, success_index INTEGER, owner TEXT, record TEXT)")
            conn.execute("CREATE TABLE successful_traces (key TEXT, trace_json TEXT)")
            for i, (key, q, ds, _) in enumerate(entries, start=1):
                rec = {"status": "ok", "qed": q, "sa_raw": 2.2, "docking_affinity": ds}
                conn.execute("INSERT INTO scores VALUES (?, ?, ?, ?)", (key, i, "test", json.dumps(rec)))
                conn.execute("INSERT INTO successful_traces VALUES (?, ?)", (key, json.dumps({"tokens": [i, 99]})))
            conn.commit()

        args = dict(db_path=db, cutoff=6, epoch=1, tokenizer=SimpleNamespace(eos_token_id=99), prefix_from_tokens_fn=decode)
        for strict_prefer, order in [(False, [4, 2, 3, 5, 6, 1]), (True, [4, 2, 3, 5, 1, 6])]:
            legacy = build_dynamic_prefix_archive(**args, static_rows=[], strict_prefer=strict_prefer)
            assert [r["source"]["success_index"] for r in legacy["rows"]] == order

        limited = build_dynamic_prefix_archive(**args, static_rows=[], compact_mw_max=380.0, compact_max_ha=16)
        assert [r["source"]["success_index"] for r in limited["rows"]] == [1, 3, 2, 5, 6, 4]
        assert limited["rows"][-1]["mother"]["online_rank"] == 0
        static_rows = [{"canonical_prefix": "C" * 16 + "[*:1]", "tokens": [100]}]  # duplicate online prefix
        static_rows.extend({"canonical_prefix": "N" + "C" * i + "[*:1]", "tokens": [100 + i]} for i in range(1, 9))
        full = build_dynamic_prefix_archive(**args, static_rows=static_rows, compact_mw_max=380.0, compact_max_ha=16)
        assert [r["library_index"] for r in full["rows"]] == list(range(12))
        assert all(count_prefix_heavy_atoms(r["canonical_prefix"]) <= 16 for r in full["rows"])
        assert len({r["canonical_prefix"] for r in full["rows"]}) == 12
        assert sum(r["source_kind"] == "static_training_fallback" for r in full["rows"]) == 7


def test_search_components_and_benchmark_plot() -> None:
    # 1. Test Delayed QED/SA Penalty behavior
    v1_cfg = make_baseline_v1_config()
    v2_cfg = make_part1_v2_config()

    # Infeasible high-affinity intermediate (DS=-11.5, QED=0.38, SA=4.2)
    rec_trap = {"status": "ok", "activity": 11.5, "qed": 0.38, "sa_raw": 4.2}
    u_v1_early = delayed_mcts_utility(rec_trap, v1_cfg, cur_step=1, prefix_heavy_atoms=10, is_terminal=False)
    u_v2_early = delayed_mcts_utility(rec_trap, v2_cfg, cur_step=1, prefix_heavy_atoms=10, is_terminal=False)
    u_v2_mature = delayed_mcts_utility(rec_trap, v2_cfg, cur_step=5, prefix_heavy_atoms=26, is_terminal=False)
    u_v2_term = delayed_mcts_utility(rec_trap, v2_cfg, cur_step=2, prefix_heavy_atoms=10, is_terminal=True)

    assert u_v1_early < 0.0, f"v1 should heavily penalize early infeasible: {u_v1_early}"
    assert u_v2_early > 0.65, f"v2 should suppress penalty at cur_step=1: {u_v2_early}"
    assert u_v2_mature < u_v2_early - 0.25, f"v2 should restore penalty at mature depth: {u_v2_mature}"
    assert u_v2_term < u_v2_early - 0.25, f"v2 must apply full penalty at terminal: {u_v2_term}"

    # Strict drug-like molecule should get positive uplift at mature depth
    rec_strict = {"status": "ok", "activity": 10.5, "qed": 0.82, "sa_raw": 2.1}
    rec_loose = {"status": "ok", "activity": 10.5, "qed": 0.55, "sa_raw": 4.2}
    assert delayed_mcts_utility(rec_strict, v2_cfg, cur_step=5, prefix_heavy_atoms=25) > delayed_mcts_utility(
        rec_loose, v2_cfg, cur_step=5, prefix_heavy_atoms=25
    )
    assert compute_penalty_scale(1, 10, False, v2_cfg) < 0.1
    assert compute_penalty_scale(5, 25, False, v2_cfg) == 1.0
    assert count_prefix_heavy_atoms("COc1ccc([*:1])cc1") == 8

    # 2. Test Target-Aware Prefix port-capping & 6+6 hybrid merge
    capped = cap_open_ports_with_h("COc1ccc2cc([*:2])ccc2c1")
    assert capped == "COc1ccc2ccccc2c1", capped

    hyb_cfg = make_part1_v2_le_hybrid_config()
    assert hyb_cfg.target_aware_prefix_mode == "le_hybrid_6_6"
    with tempfile.TemporaryDirectory() as tmp_h:
        ta_doc = {
            "metadata": {"target": "parp1"},
            "rows": [
                {"canonical_prefix": f"c1ccc([*:1])cc1" if i == 0 else f"C{'C'*i}c1ccc([*:1])cc1", "murcko_core": f"ta_core_{i}", "tokens": [1, i], "cur_step": 1}
                for i in range(10)
            ],
        }
        v1_doc = {
            "metadata": {"target": "parp1"},
            "rows": [
                {"canonical_prefix": f"N{'C'*i}c1ccncc1([*:1])", "murcko_core": f"v1_core_{i}", "tokens": [2, i], "cur_step": 1}
                for i in range(10)
            ],
        }
        hdoc = build_hybrid_prefixes(ta_doc, v1_doc, Path(tmp_h) / "hyb.json", n_ta=6, n_v1=6, total_k=12)
        assert len(hdoc["rows"]) == 12
        assert hdoc["metadata"]["n_target_aware"] == 6
        assert hdoc["metadata"]["n_own_rl"] == 6
        assert [r["hybrid_origin"] for r in hdoc["rows"][:4]] == [
            "target_aware_le", "own_rl_training", "target_aware_le", "own_rl_training"
        ]

    # 3. Test TransformedExtraTreesSurrogate (all 4 modes + CV)
    smiles_pool = [
        "COc1ccc2cc(-c3ccccc3)ccc2c1",
        "O=C(Nc1ccccc1)c1ccnc(Nc2ccccc2Cl)n1",
        "Cc1ccc(C(=O)Nc2ccc(F)cc2)cc1",
        "COc1ccc(N2CCN(C(=O)c3ccncc3)CC2)cc1",
        "O=C(c1ccc(Cl)cc1)N1CCC(O)CC1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(=O)Nc1ccc(O)cc1",
        "O=C(O)c1ccccc1OC(C)=O",
        "c1ccc(-c2nc3ccccc3[nH]2)cc1",
        "Cc1cc(C)c(S(=O)(=O)N2CCOCC2)c(C)c1",
    ]
    rng = np.random.default_rng(42)
    X_list, y_list = [], []
    for i in range(60):
        smi = smiles_pool[i % len(smiles_pool)]
        md, x = featurize_smiles_2057(smi)
        assert md["status"] == "ok" and x.shape == (2057,)
        X_list.append(x)
        y_list.append(-6.5 - 0.4 * (i % 10) + float(rng.normal(0, 0.25)))
    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float64)

    for mode in ("mean", "quantile", "top5_classifier", "hybrid_quantile_top5"):
        surr = TransformedExtraTreesSurrogate(mode=mode, n_estimators=32)
        metrics = surr.fit(X, y, run_cv=True)
        assert "cv_top5_roc_auc_hybrid" in metrics
        out = surr.predict_candidates(smiles_pool[:4] + [None])
        assert len(out) == 5
        assert all(o["status"] == "ok" and np.isfinite(o["predicted_docking_affinity"]) for o in out[:4])
        assert out[4]["status"] == "invalid"
        if mode == "quantile":
            assert out[0]["predicted_quantile_ds"] <= out[0]["predicted_mean_ds"] + 1e-6

    # 4. Test Benchmark5 evaluator & plot
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        sp = tp / "scores.jsonl"
        with sp.open("w", encoding="utf-8") as f:
            for i in range(30):
                f.write(
                    json.dumps(
                        {
                            "status": "ok",
                            "smiles": smiles_pool[i % len(smiles_pool)],
                            "docking_affinity": -9.0 - 0.1 * i,
                            "qed": 0.78 if i % 2 == 0 else 0.55,
                            "sa_raw": 2.3 if i % 2 == 0 else 3.8,
                            "success_index": i + 1,
                        }
                    )
                    + "\n"
                )
        import pandas as pd

        r1 = evaluate_pool_benchmark5(sp, "baseline_v1", "parp1", 42)
        r2 = evaluate_pool_benchmark5(sp, "part1_optimized_v2", "parp1", 42)
        plot_part1_comparison(pd.DataFrame([r1, r2]), tp)
        assert (tp / "fig_part1_benchmark5_comparison.png").exists()
