"""Fast leaf-gate tests using RDKit and small, locally fitted ExtraTrees ensembles."""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors, QED


from pyxis.plugin.leaf_gate_plugin import (
    OnlineExtraTreesSurrogate, PluginConfig, PyxisLeafGatePlugin, compute_mol_descriptors,
)


IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
NAPROXEN = "COc1ccc2cc(C(C)C(=O)O)ccc2c1"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ACETAMINOPHEN = "CC(=O)Nc1ccc(O)cc1"


def make_plugin(mode="pyxis_plugin", **settings):
    settings.setdefault("epsilon", 0.0)
    settings.setdefault("online_diversity_bonus", 0.0)
    return PyxisLeafGatePlugin(PluginConfig(mode=mode, **settings))


def fixed_predictions(plugin, affinities):
    def predict(smiles):
        return [dict(predicted_docking_affinity=affinities[s], predicted_mean_ds=affinities[s],
                     predicted_p_top5=0.0, is_fitted=True) for s in smiles]

    return patch.object(plugin.surrogate, "predict", side_effect=predict)


class DescriptorTests(unittest.TestCase):
    def test_exact_descriptors_and_invalid_leaves(self):
        row = compute_mol_descriptors("OCC")
        mol = Chem.MolFromSmiles("CCO")
        self.assertEqual(row["canonical_smiles"], "CCO")
        self.assertEqual((row["canonical"], row["heavy_atoms"], row["tier"]), ("CCO", 3, "fallback"))
        self.assertAlmostEqual(row["qed"], QED.qed(mol))
        self.assertAlmostEqual(row["mw"], Descriptors.MolWt(mol))
        self.assertAlmostEqual(row["sa_raw"], 1.9802570386349831)
        self.assertAlmostEqual(row["sa_desirability"], (10.0 - row["sa_raw"]) / 9.0)
        self.assertEqual(compute_mol_descriptors(IBUPROFEN)["tier"], "strict")
        self.assertEqual(compute_mol_descriptors(ASPIRIN)["tier"], "standard")
        with rdBase.BlockLogs():
            for invalid in (None, "", "  ", "C1", "C[*:1]"):
                self.assertIsNone(compute_mol_descriptors(invalid))

    def test_runtime_sources_cache_isolation_and_rdkit_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "utils").mkdir()
            (root / "sascorer.py").write_text("def calculateScore(mol): return 4.0\n", encoding="utf-8")
            (root / "utils/chem_utils.py").write_text(
                "import sascorer\ndef get_sa(mol): return 0.1875 * sascorer.calculateScore(mol)\n", encoding="utf-8")
            with patch.object(QED, "qed", wraps=QED.qed) as qed:
                row = compute_mol_descriptors("OCC", tmp)
                self.assertEqual((row["sa_raw"], row["sa_desirability"]), (3.25, 0.75))
                row["sa_raw"] = 100
                self.assertEqual(compute_mol_descriptors("CCO", tmp)["sa_raw"], 3.25)
                qed.assert_called_once()

            standalone = root / "standalone"
            standalone.mkdir()
            (standalone / "sascorer.py").write_text("def calculateScore(mol): return 2.5\n", encoding="utf-8")
            self.assertEqual(compute_mol_descriptors("OCC", str(standalone))["sa_raw"], 2.5)
            broken = root / "incomplete"
            broken.mkdir()
            (broken / "sascorer.py").write_text("def calculateScore(mol): raise FileNotFoundError()\n",
                                                 encoding="utf-8")
            (broken / "utils").mkdir()
            (broken / "utils/chem_utils.py").write_text("def get_sa(mol): raise FileNotFoundError()\n",
                                                       encoding="utf-8")
            self.assertEqual(compute_mol_descriptors("OCC", str(broken)), compute_mol_descriptors("OCC"))

    def test_exact_tier_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sascorer.py"
            path.write_text("def calculateScore(mol): return mol.GetNumHeavyAtoms()\n", encoding="utf-8")
            for smiles, qed, expected in [("CC", 0.70, "standard"), ("CCC", 0.80, "standard"),
                                          ("CCO", 0.50, "fallback"), ("CCCCC", 0.80, "fallback")]:
                with self.subTest(smiles=smiles), patch.object(QED, "qed", return_value=qed):
                    self.assertEqual(compute_mol_descriptors(smiles, tmp)["tier"], expected)


class SelectionTests(unittest.TestCase):
    def test_default_config(self):
        cfg = PluginConfig()
        self.assertEqual((cfg.mode, cfg.seed, cfg.epsilon, cfg.online_diversity_bonus),
                         ("pyxis_plugin", 42, 0.15, 0.03))
        self.assertEqual((cfg.min_fit_samples, cfg.refit_every, cfg.surrogate_n_estimators), (80, 120, 64))

    def test_modes_filter_canonical_identities_and_preserve_stereo(self):
        left, right = "F[C@H](Cl)Br", "F[C@@H](Cl)Br"
        for mode in ("original", "pyxis_plugin", "coupled_penalty"):
            with self.subTest(mode=mode), rdBase.BlockLogs():
                plugin = make_plugin(mode)
                seen = {"C(C)O"}
                chosen, _ = plugin.select_candidates(["CCO", "", "C1", "NCC", left, "OCC", right, "CCN"],
                                                      k_select=9, seen=seen)
                self.assertCountEqual(chosen, ["CCN", left, right])
                self.assertEqual(seen, {"C(C)O"})
                self.assertEqual(len(plugin._recent_fps), 3)
                self.assertEqual(plugin._recent_fps.maxlen, 256)
                self.assertEqual(plugin.select_candidates(["CCN"], seen={"NCC"})[0], [])
                self.assertEqual(plugin.select_candidates([IBUPROFEN], k_select=0)[0], [])
                self.assertEqual(plugin.get_telemetry()["total_batches"], 3)
        with self.assertRaises(ValueError):
            PluginConfig(mode="unknown")

    def test_original_preserves_order_and_ignores_predictions(self):
        plugin = make_plugin("original", epsilon=1.0)
        with patch.object(plugin.surrogate, "predict", side_effect=AssertionError("unexpected prediction")):
            chosen, info = plugin.select_candidates(["OCC", "CCO", ASPIRIN, IBUPROFEN], k_select=2)
        self.assertEqual(chosen, ["CCO", ASPIRIN])
        self.assertEqual(info["selected_tiers"], ["fallback", "standard"])

    def test_cascade_detects_strictly_better_non_strict_prediction(self):
        plugin = make_plugin()
        pool = ["CCO", ASPIRIN, IBUPROFEN, NAPROXEN]
        affinities = {"CCO": -15.0, ASPIRIN: -9.5, IBUPROFEN: -8.0, NAPROXEN: -10.0}
        with fixed_predictions(plugin, affinities):
            chosen, batch = plugin.select_candidates(pool, k_select=3)
            self.assertEqual(chosen, [NAPROXEN, IBUPROFEN, ASPIRIN])
            self.assertEqual(batch["traps_intercepted"], 1)
            # A tie with the only eligible strict molecule does not count.
            affinities[ASPIRIN] = -10.0
            chosen, batch = plugin.select_candidates(pool, seen={"OCC", IBUPROFEN})
            self.assertEqual(chosen, [NAPROXEN])
            self.assertEqual(batch["traps_intercepted"], 0)
        self.assertEqual(plugin.select_candidates(pool, k_select=4)[1]["selected_tiers"],
                         ["strict", "strict", "standard", "fallback"])
        telemetry = plugin.get_telemetry()
        self.assertEqual(json.loads(json.dumps(telemetry, allow_nan=False)), {
            "total_batches": 3, "selected_strict": 5, "selected_standard": 2,
            "selected_fallback": 1, "traps_intercepted": 1,
        })
        telemetry["total_batches"] = 99
        self.assertEqual(plugin.get_telemetry()["total_batches"], 3)

    def test_tier_scores_and_online_diversity(self):
        plugin = make_plugin()
        # The descriptor proxy prefers naproxen until docking observations are available.
        self.assertEqual(plugin.select_candidates([IBUPROFEN, NAPROXEN])[0], [NAPROXEN])
        long_chain = "C" * 34
        scores = {IBUPROFEN: -9.0, NAPROXEN: -8.9, ASPIRIN: -7.2, ACETAMINOPHEN: -7.0,
                  long_chain: -15.0, "CCO": -2.0}
        with fixed_predictions(plugin, scores):
            self.assertEqual(plugin.select_candidates([NAPROXEN, IBUPROFEN])[0], [IBUPROFEN])
            self.assertEqual(plugin.select_candidates([ASPIRIN, ACETAMINOPHEN])[0], [ACETAMINOPHEN])
            self.assertEqual(plugin.select_candidates([long_chain, "CCO"], cur_step=1)[0], ["CCO"])
        plugin = make_plugin(online_diversity_bonus=0.03)
        scores[IBUPROFEN] = scores[NAPROXEN]
        with fixed_predictions(plugin, scores):
            self.assertEqual(plugin.select_candidates([IBUPROFEN, NAPROXEN])[0], [IBUPROFEN])
            self.assertEqual(plugin.select_candidates([IBUPROFEN, NAPROXEN])[0], [NAPROXEN])

    def test_epsilon_explores_only_the_active_pool(self):
        pool = ["CCO", ASPIRIN, IBUPROFEN, NAPROXEN]
        sequences = []
        for _ in range(2):
            plugin = make_plugin(seed=19, epsilon=1.0)
            sequences.append([plugin.select_candidates(pool)[0][0] for _ in range(24)])
        self.assertEqual(sequences[0], sequences[1])
        self.assertEqual(set(sequences[0]), {IBUPROFEN, NAPROXEN})

    def test_coupled_penalty_can_select_standard_over_strict(self):
        plugin = make_plugin("coupled_penalty", epsilon=1.0)
        scores = {IBUPROFEN: -1.0, ASPIRIN: -15.0, "CCO": -20.0}
        with fixed_predictions(plugin, scores):
            chosen, info = plugin.select_candidates(scores, k_select=2, cur_step=1, prefix_heavy_atoms=4)
        self.assertEqual(chosen, [ASPIRIN, IBUPROFEN])
        self.assertEqual(info["traps_intercepted"], 0)

    def test_64_slots_cascade_and_fixed_exploration_quota(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        plugin = make_plugin(seed=17, epsilon=0.15, runtime_dir=temp.name)
        pool = ["C" * n for n in range(1, 81)]

        def descriptor(smi, runtime):
            n = len(smi)
            tier = "strict" if n <= 40 else "standard" if n <= 70 else "fallback"
            return dict(canonical=smi, qed=0.8 if tier == "strict" else 0.6, sa_raw=2.0,
                        sa_desirability=8 / 9, mw=300.0, heavy_atoms=n, tier=tier)

        with patch("pyxis.plugin.leaf_gate_plugin._descriptors", side_effect=descriptor), \
                fixed_predictions(plugin, {s: -len(s) / 10 for s in pool}):
            chosen, info = plugin.select_candidates(pool[::-1], k_select=64)
        active = pool[40:70][::-1]
        draws = random.Random(17).sample(active, 10)
        expected_standard = [s for s in active if s not in draws][:14] + draws
        self.assertEqual(chosen, pool[:40][::-1] + expected_standard)
        self.assertEqual(info["selected_tiers"], ["strict"] * 40 + ["standard"] * 24)


class SurrogateTests(unittest.TestCase):
    def test_observation_filter_fit_schedule_and_hybrid_prediction(self):
        plugin = make_plugin(min_fit_samples=4, refit_every=2, surrogate_n_estimators=8, seed=17)
        model = plugin.surrogate

        def observation(smiles, ds):
            return dict(status="ok", smiles=smiles, docking_affinity=ds)

        invalid = [dict(status="failed", smiles="CO", docking_affinity=-20.0), observation(None, -9),
                   observation("CC", float("nan")), observation("CC", float("inf")), observation("CC", "bad"),
                   observation("C[*]", -12), observation("C1", -11)]
        with rdBase.BlockLogs():
            plugin.observe(invalid + [observation("CCO", -5), observation("CCN", -7), observation(ASPIRIN, -12)])
        self.assertEqual(len(model.history), 3)
        cold = model.predict(["CCO"])[0]
        self.assertFalse(cold["is_fitted"])
        self.assertIsNone(cold["predicted_docking_affinity"])
        plugin.observe([dict(observation(IBUPROFEN, -8), cache_hit=True)])
        self.assertTrue(model.is_fitted)
        fitted = model.regressor
        for estimator in (fitted, model.classifier):
            self.assertEqual((estimator.n_features_in_, estimator.n_estimators, estimator.max_features,
                              estimator.random_state, estimator.n_jobs), (2048, 8, 0.5, 17, 2))
        with rdBase.BlockLogs():
            rows = model.predict(["CCCO", "C1", ASPIRIN, "CCO"])
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles("CCCO"), 2, nBits=2048)
        x = np.asarray(fp, dtype=np.float32).reshape(1, -1)
        trees = [tree.predict(x)[0] for tree in fitted.estimators_]
        probability = model.classifier.predict_proba(x)[0, 1]
        self.assertAlmostEqual(rows[0]["predicted_docking_affinity"], np.quantile(trees, 0.10) - 1.8 * probability)
        self.assertAlmostEqual(rows[0]["predicted_mean_ds"], np.mean(trees))
        self.assertAlmostEqual(rows[0]["predicted_p_top5"], probability)
        self.assertIsNone(rows[1]["predicted_docking_affinity"])
        self.assertEqual((rows[2]["predicted_p_top5"], rows[3]["predicted_p_top5"]), (1.0, 0.0))
        self.assertTrue(rows[2]["is_fitted"])
        plugin.observe([observation("CO", -10)])
        self.assertIs(model.regressor, fitted)
        plugin.observe([observation("C", None)])
        self.assertIs(model.regressor, fitted)
        plugin.observe([observation("CCC", -6)])
        self.assertIsNot(model.regressor, fitted)
        self.assertAlmostEqual(model.predict(["CO"])[0]["predicted_mean_ds"], -10.0)

    def test_tied_affinities_train_a_single_positive_class(self):
        model = OnlineExtraTreesSurrogate(PluginConfig(min_fit_samples=2, surrogate_n_estimators=2,
                                                      surrogate_cls_boost_kcal=0.7))
        model.observe([dict(status="ok", smiles=s, docking_affinity=-8) for s in ("CC", "CCO")])
        row = model.predict(["CCN"])[0]
        self.assertEqual((row["predicted_mean_ds"], row["predicted_p_top5"]), (-8.0, 1.0))
        self.assertAlmostEqual(row["predicted_docking_affinity"], -8.7)

    def test_default_forests_and_clipped_hybrid_affinity(self):
        model = OnlineExtraTreesSurrogate(seed=19, min_fit_samples=2)
        model.observe([dict(status="ok", smiles=s, docking_affinity=-100) for s in ("CC", "CCO")])
        self.assertEqual(model.regressor.n_estimators, 64)
        self.assertEqual(model.classifier.n_estimators, 64)
        prediction = model.predict(["CCN"])[0]
        self.assertEqual(prediction["predicted_mean_ds"], -100)
        self.assertEqual(prediction["predicted_docking_affinity"], -30)


class RewardTests(unittest.TestCase):
    def test_depth_delay_coupled_penalties_and_fitness(self):
        record = dict(status="ok", docking_affinity=-10.5, qed=0.55, sa_raw=4.0, mw=395.0)
        dock, sa = 10.5 / 15, 6 / 9
        shortfall = (0.70 - 0.55) / 0.70 + 1 / 7
        pyxis_full = 0.60 * dock + 0.32 * 0.55 + 0.08 * sa - 0.28 * shortfall - 0.0045 * 25
        coupled_full = 0.56 * dock + 0.34 * 0.55 + 0.10 * sa - 0.32 * shortfall - 0.0055 * 45
        pyxis, coupled = make_plugin(), make_plugin("coupled_penalty")
        for step, atoms, scale in [(1, 8, 0.05), (4, 12, 0.05), (3, 15, 0.525), (4, 18, 1.0)]:
            with self.subTest(step=step, atoms=atoms):
                expected = (1 - scale) * dock + scale * pyxis_full
                self.assertAlmostEqual(pyxis.compute_reward(record, step, atoms), expected)
                self.assertAlmostEqual(pyxis.positive_fitness(record, step, atoms), expected + 1)
                self.assertAlmostEqual(coupled.compute_reward(record, step, atoms), coupled_full)
                self.assertAlmostEqual(coupled.positive_fitness(record, step, atoms), coupled_full + 1)
        self.assertAlmostEqual(pyxis.compute_reward(record, 1, 8, is_terminal=True), pyxis_full)
        custom = make_plugin(suppress_until_step=4, full_penalty_from_step=6,
                             suppress_heavy_atoms=18, full_heavy_atoms=22)
        self.assertAlmostEqual(custom.compute_reward(record, 5, 20), 0.475 * dock + 0.525 * pyxis_full)
        self.assertNotIn("activity", record)

    def test_terminal_strict_bonus_and_weight_cap_with_known_smiles(self):
        record = dict(status="ok", smiles=IBUPROFEN, docking_affinity=-12, qed=0.82, sa_raw=2.0, mw=520)
        sa = 8 / 9
        pyxis = 0.60 * 0.8 + 0.32 * 0.82 + 0.08 * sa + 0.22 - 0.35
        # This molecule earns the paper v2.2 arm's full ligand-efficiency bonus.
        coupled = 0.56 * 0.8 + 0.34 * 0.82 + 0.10 * sa + 0.28 - 0.40 + 0.12
        self.assertAlmostEqual(make_plugin().compute_reward(record, is_terminal=True), pyxis)
        self.assertAlmostEqual(make_plugin("coupled_penalty").compute_reward(record, cur_step=1), coupled)

    def test_original_product_and_positive_floors(self):
        record = dict(status="ok", docking_affinity=-8, qed=0.60, sa_desirability=0.75)
        original = make_plugin("original")
        expected = 8 / 20 * 0.60 * 0.75
        self.assertAlmostEqual(original.compute_reward(record), expected)
        self.assertAlmostEqual(original.positive_fitness(record), expected)
        self.assertAlmostEqual(original.compute_reward(dict(record, docking_affinity=-25)), 0.60 * 0.75)
        for unsuccessful in (dict(record, docking_affinity=1), {"status": "failed"}):
            self.assertGreater(original.positive_fitness(unsuccessful), 1e-6)
        for mode in ("pyxis_plugin", "coupled_penalty"):
            plugin = make_plugin(mode)
            self.assertEqual(plugin.positive_fitness({"status": "failed"}), 1e-4)
            poor = dict(status="ok", activity=10.0, qed=0.0, sa_raw=10.0, mw=600.0)
            self.assertEqual(plugin.positive_fitness(poor, is_terminal=True), 1e-4)
            self.assertGreater(plugin.positive_fitness(record), plugin.positive_fitness(poor))


class RunnerTests(unittest.TestCase):
    def test_ga_supplies_the_full_unseen_offspring_pool(self):
        from benchmarks.baselines.run_graph_ga_plugin import offspring

        parents = [Chem.MolFromSmiles("CCCCCCCC")]
        raw = iter(["C", "CCCCCCCC", "CCCCCCCO", "OCCCCCCC", "CCCCCCCN"])
        fresh = offspring(lambda *_: Chem.MolFromSmiles(next(raw)), parents, [1.0], 2, {"CCCCCCCC"})
        self.assertEqual(fresh, ["CCCCCCCO", "CCCCCCCN"])
        with self.assertRaisesRegex(RuntimeError, "0 of 2"):
            offspring(lambda *_: None, parents, [1.0], 2, set())

    def test_failed_docks_spend_calls_and_completed_run_reopens(self):
        from benchmarks.baselines.run_graph_ga_plugin import CallBudgetDockingRun, plugin_docking_run

        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(output_root=Path(tmp), arm_name=None, mode="original", target="parp1",
                                      seed=42, budget=3, dock_workers=1, python=Path(sys.executable), runtime=Path(tmp))
            run = CallBudgetDockingRun(Path(tmp), "graph_ga_original", "parp1", 42, 3, 1, args.python, args.runtime)
            responses = [dict(docking_calls=2, records=[dict(status="ok", smiles="CCO"),
                                                        dict(status="docking_failed", smiles="CC")]),
                         dict(docking_calls=3, records=[dict(status="ok", smiles="CCN")])]
            run.process = SimpleNamespace(stdin=io.StringIO(),
                                          stdout=io.StringIO("\n".join(map(json.dumps, responses)) + "\n"))
            run.started = time.perf_counter()
            run.score(["CCO", "CC"], stage="init", step=0)
            self.assertEqual(run.remaining, 1)
            run.score(["CCN", "CCF"], stage="ga", step=1)
            self.assertEqual(run.score(["CCC"], stage="ga", step=2), [])
            dispatched = [json.loads(line)["smiles"] for line in run.process.stdin.getvalue().splitlines()]
            self.assertEqual(dispatched, [["CCO", "CC"], ["CCN"]])
            with redirect_stdout(io.StringIO()):
                run.finish(method="GraphGA_Jensen2019", plugin_host="graph_ga", plugin_mode="original")
            self.assertEqual(json.loads(run.summary_path.read_text())["stats"],
                             dict(docking_calls=3, docking_successes=2))
            with plugin_docking_run(args, "graph_ga") as reopened:
                self.assertTrue(reopened.completed)
                self.assertEqual(reopened.remaining, 0)
            args.budget = 4
            with self.assertRaises(ValueError), plugin_docking_run(args, "graph_ga"):
                pass

    def test_batched_rationale_decodes_keep_repeated_root_slots(self):
        from benchmarks.baselines.run_rationalerl_plugin import decode_groups

        decoder = Mock()
        decoder.decode.side_effect = [["a0", "a1", "a2", "b0"], ["b1", "b2", "a3", "a4"], ["a5"]]
        groups = list(decode_groups(decoder, ["a", "b", "a"], proposal_k=3, batch_size=4))
        self.assertEqual(groups, [("a", ["a0", "a1", "a2"]), ("b", ["b0", "b1", "b2"]),
                                  ("a", ["a3", "a4", "a5"])])
        self.assertEqual([call.args[0] for call in decoder.decode.call_args_list],
                         [["a", "a", "a", "b"], ["b", "b", "a", "a"], ["a"]])


class EvaluationTests(unittest.TestCase):
    def test_paper_metrics_and_reports_from_synthetic_scores(self):
        from evaluation.eval_plugin_validation import evaluate

        # ceil(5% of 41) is three. The third Strict-qualified molecule ties the active median.
        values = [("c1ccccc1", -12, 0.8, 2), ("Cc1ccccc1", -11, 0.8, 2.9), ("C1CCCCC1", -10, 0.9, 2),
                  ("CCCO", -9, 0.75, 2), ("c1ccncc1", -15, 0.70, 2), ("C1CCCC1", -16, 0.8, 3),
                  ("CCF", -16, 0.50, 2), ("CCCl", -16, 0.9, 5)]
        values.extend(("N" + "C" * n, -8, 0.4, 6) for n in range(1, 34))
        rows = [dict(status="ok", smiles=s, docking_affinity=ds, qed=qed, sa_raw=sa, mw=999)
                for s, ds, qed, sa in values]
        rows.extend([dict(rows[0], docking_affinity=-1e24), dict(rows[0], status="docking_failed")])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm, host, mode in [("chemtsv2_original", None, "original"),
                                    ("rationalerl_coupled_penalty", None, "coupled_penalty"),
                                    ("custom_graph_arm", "graph_ga", "pyxis_plugin")]:
                directory = root / "runs" / arm / "parp1/seed42/evaluation"
                directory.mkdir(parents=True)
                summary = dict(status="completed", stats=dict(docking_calls=43, docking_successes=42),
                               plugin_telemetry=dict(traps_intercepted=7 if mode == "pyxis_plugin" else 0))
                if host:
                    summary.update(plugin_host=host, plugin_mode=mode)
                (directory / "scores.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
                (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            captured = io.StringIO()
            with redirect_stdout(captured):
                report = evaluate(root)
            self.assertEqual(report, json.loads((root / "plugin_validation_summary.json").read_text(encoding="utf-8")))
            markdown = (root / "plugin_validation_summary.md").read_text(encoding="utf-8")
            self.assertEqual(markdown, captured.getvalue())
            for heading in ("## ChemTSv2", "## RationaleRL", "## Graph GA"):
                self.assertIn(heading, markdown)
            metrics = next(r for r in report["per_run"] if r["mode"] == "pyxis_plugin")
            self.assertEqual(metrics["pool_size"], 41)
            self.assertEqual(metrics["active_median_ds"], -10)
            self.assertAlmostEqual(metrics["strict_hit_ratio_pct"], 200 / 41)
            self.assertAlmostEqual(metrics["standard_hit_ratio_pct"], 400 / 41)
            self.assertEqual(metrics["strict_retention_pct"], 50)
            self.assertEqual(metrics["ds_top5pct_strict_qual"], -11)
            self.assertEqual(metrics["strict_scaffolds"], 1)
            self.assertEqual(metrics["traps_intercepted"], 7)
            for col, key in [(1, "ds_mean"), (2, "qed_mean"), (3, "sa_mean")]:
                self.assertAlmostEqual(metrics[key], sum(v[col] for v in values) / 41)
            expected_mw = sum(Descriptors.MolWt(Chem.MolFromSmiles(s)) for s, *_ in values) / 41
            self.assertAlmostEqual(metrics["mw_mean"], expected_mw)

    def test_missing_strict_pool_and_empty_scaffold(self):
        from evaluation.eval_plugin_validation import compute_metrics

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.jsonl"
            row = dict(status="ok", smiles="CCC", qed=0.7, sa_raw=2, docking_affinity=-8.785)
            path.write_text(json.dumps(row), encoding="utf-8")
            metrics = compute_metrics(path, "5ht1b")
            self.assertEqual(metrics["standard_hit_ratio_pct"], 100)
            self.assertIsNone(metrics["ds_top5pct_strict_qual"])
            self.assertIsNone(metrics["traps_intercepted"])
            path.write_text(json.dumps(dict(row, qed=0.8)), encoding="utf-8")
            metrics = compute_metrics(path, "5ht1b")
            self.assertEqual(metrics["strict_hit_ratio_pct"], 100)
            self.assertEqual(metrics["strict_scaffolds"], 0)
            path.write_text("", encoding="utf-8")
            self.assertIsNone(compute_metrics(path, "5ht1b")["ds_mean"])
