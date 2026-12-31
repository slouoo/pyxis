import csv
import json
import os
import py_compile
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from scipy.stats import wilcoxon

from evaluation import eval_ablation_3seed as evaluation
from pyxis import config

ROOT = Path(__file__).resolve().parents[1]


def test_fast_chem_stages(monkeypatch, tmp_path):
    from pyxis.search.runner import _install_fast_chem_stages_hook

    class Docking:
        def _stage(self, *args):
            return args

    def gen(src, dst):
        print(f"gen {src} {dst} {os.getpid()}")

    def convert(src, dst):
        if src == "fail":
            raise ValueError("conversion failed")
        if src == "sleep":
            time.sleep(10)
        print(f"convert {src} {dst} {os.getpid()}", file=sys.stderr)

    mod = SimpleNamespace(EvidenceDocking=Docking, _gen=gen, _convert=convert,
                          binding=lambda path: path.name,
                          write_new=lambda path, info: path.write_text(json.dumps(info)))
    original = Docking._stage
    monkeypatch.delenv("PYXIS_FAST_CHEM_STAGES", raising=False)
    assert not _install_fast_chem_stages_hook(mod)
    assert Docking._stage is original
    monkeypatch.setenv("PYXIS_FAST_CHEM_STAGES", " YES ")
    if not hasattr(os, "fork"):
        assert not _install_fast_chem_stages_hook(mod)
        assert Docking._stage is original
        return

    assert _install_fast_chem_stages_hook(mod)
    patched = Docking._stage
    assert _install_fast_chem_stages_hook(mod)
    assert Docking._stage is patched
    dock = Docking()
    args = (["qvina02"], 3, tmp_path, "dock")
    assert dock._stage(*args) == args
    for tag, action, label in [("gen3d", "chem_gen", "gen"), ("convert", "chem_convert", "convert")]:
        cmd = ("python", "-m", "scoring", action, "src", "dst")
        stdout, info = dock._stage(cmd, 3, tmp_path, tag)
        prefix, pid = stdout.strip().rsplit(" ", 1)
        assert prefix == f"{label} src dst" and int(pid) != os.getpid()
        assert (tmp_path / (tag + ".stdout")).read_text() == stdout
        assert json.loads((tmp_path / (tag + ".EXIT.json")).read_text()) == info
        assert info["command"] == list(cmd) and info["returncode"] == 0
        assert info["stdout"] == tag + ".stdout" and not info["timed_out"]

    for src, error, message in [("fail", RuntimeError, "convert exited 1"),
                                ("sleep", TimeoutError, "convert timeout")]:
        out = tmp_path / src
        out.mkdir()
        cmd = ["python", "-m", "scoring", "chem_convert", src, "dst"]
        with pytest.raises(error, match=message):
            dock._stage(cmd, 0.1 if src == "sleep" else 3, out, "convert")
        info = json.loads((out / "convert.EXIT.json").read_text())
        assert info["timed_out"] == (src == "sleep")
        if src == "fail":
            assert info["returncode"] == 1
            assert "ValueError: conversion failed" in (out / "convert.stdout").read_text()
        else:
            assert info["returncode"] < 0


@pytest.mark.parametrize("script", [
    "evaluation/eval_ablation_3seed.py",
    "figures/fig3_ablation.py",
    "figures/figS2_ablation_ext.py",
])
def test_script_syntax(script, tmp_path):
    py_compile.compile(str(ROOT / script),
                       cfile=str(tmp_path / "script.pyc"), doraise=True)


def test_reduce_three_seed_metrics():
    rows = [dict(hit=x, curve=[0, 2*x]) for x in (1, 2, 3)]
    assert evaluation.reduce_metrics(rows) == dict(hit=2, curve=[0, 4])
    assert evaluation.reduce_metrics(rows, sd=True) == dict(hit=1, curve=[0, 2])


def test_asset_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("PYXIS_EXTRA10_RECEPTOR_DIR", raising=False)
    for name in ("DATA", "MODEL", "RECEPTOR"):
        monkeypatch.setenv(f"PYXIS_{name}_DIR", str(tmp_path / name.lower()))
    cfg = runpy.run_path(config.__file__)
    assert cfg["SERVER_VOCAB"] == tmp_path / "data" / "VOCAB.json"
    assert cfg["SERVER_NATIVE_BASE"] == tmp_path / "model" / "native_best.pt"
    assert cfg["EXTRA10_RECEPTOR_DIR"] == tmp_path / "receptor"

def test_production_pool_budget(tmp_path):
    path = tmp_path / "scores.jsonl"
    with path.open("w") as stream:
        for i in range(3001):
            # Exactly 100 qualify: the top-150 metric must use all 100.
            row = dict(smiles=f"[{i+1}CH3]C", status="ok", qed=0.8 if i < 100 else 0.7,
                       sa_raw=2.0, ds=-12 if i == 0 or i == 3000 else -10)
            stream.write(json.dumps(row) + "\n")
    metrics, outcomes = evaluation.pool_metrics(path, "parp1")
    assert len(outcomes) == 3000
    assert metrics["ds_top5pct_strict_qual"] == pytest.approx(-10.02)
    assert metrics["cum_strict_hits"] == 1
    assert metrics["chunk_strict_pct"] == pytest.approx([100 / 300] + [0] * 9)


def test_three_seed_evaluation_and_figures(tmp_path, monkeypatch):
    # A smaller pool exercises the same ten equal chunks in all 135 cells.
    monkeypatch.setattr(evaluation, "BUDGET", 100)
    seeds = [42, 43, 44]
    roots = [tmp_path / "old", tmp_path / "new"]
    for a, arm in enumerate(evaluation.ARMS):
        for t, target in enumerate(evaluation.TARGETS):
            for s, seed in enumerate(seeds):
                directory = roots[int(s > 0)] / arm / target / f"seed{seed}" / "evaluation"
                directory.mkdir(parents=True)
                rows = [dict(smiles=f"[{i+1}CH3]c1ccccc1", qed=0.75 if i < 50 else 0.6,
                             docking_affinity=-11 if i < 20-a+t+s else -8, sa_raw=2.4, status="ok")
                        for i in range(101)]
                prefix = [dict(rows[0], status="failed"), dict(rows[1], docking_affinity=-1e24), rows[0]]
                path = directory / "scores.jsonl"
                path.write_text("".join(json.dumps(r)+"\n" for r in prefix+rows))
                if arm == evaluation.FULL:
                    ps = [dict(canonical="CCC", qed=0.45, sa_raw=4, predicted_docking_affinity=-12),
                          dict(canonical=rows[0]["smiles"], qed=0.75, sa_raw=2.4, predicted_docking_affinity=-10)]
                    event = dict(event="selection", predictions=ps, batch_id=0, selected_index=1)
                    (directory / "proposals").mkdir()
                    (directory / "proposals" / "tree.jsonl").write_text(json.dumps(event))
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["eval", "--runs-dir", str(roots[0]), "--extra-runs-dir",
                                      str(roots[1]), "--out-dir", str(out), "--seeds", *map(str, seeds)])
    evaluation.main()
    path = out / "ablation_3seed_metrics.json"
    data = json.loads(path.read_text())
    assert data["seeds"] == seeds and data["n_seeds"] == len(seeds)
    full = evaluation.FULL
    pool = data["per_pool"][full]["42"]["parp1"]
    assert pool["cum_strict_hits"] == 20
    assert pool["strict_scaffolds"] == 1
    assert pool["ob"] == {"10": 10, "50": 100, "100": 100, "200": 100}
    assert data["five_target_means"][full]["strict_hit_ratio_pct"] == pytest.approx(23)
    assert data["five_target_sds"][full]["strict_hit_ratio_pct"] == pytest.approx(1)
    assert data["per_target_strict_hit_ratio_pct_sd"][full]["fa7"] == pytest.approx(1)
    assert data["per_target_cumulative_sd"]["fa7"][full][-1] == pytest.approx(1)
    assert data["selection_leaves"] == data["trap_interception"]["n_intercepted_leaves"] == 15
    assert data["k_sweep"]["1"]["tier1_capture_pct"] == 0
    assert data["k_sweep"]["12"]["tier1_capture_pct"] == 100
    assert data["tier_breakdown"]["global"]["t1_strict_pct"] == 100
    for name, n in [("summary", 9), ("per_target", 45)]:
        with (out / f"ablation_3seed_{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == n
    with (out / "ablation_3seed_wilcoxon.csv").open() as f:
        tests = [r for r in csv.DictReader(f) if r["metric"] == "cum_strict_hits"]
    assert len(tests) == 9 and all(r["n"] == "15" for r in tests)
    assert float(tests[0]["p_value"]) == pytest.approx(wilcoxon([1]*15).pvalue)

    # The standalone ablation renderer needs only local scores, unlike the
    # manuscript panels that combine multiple independent study archives.
    import pandas as pd
    from evaluation.evaluate_benchmark5 import evaluate_pool_benchmark5, plot_part4_ablation

    pools = [
        evaluate_pool_benchmark5(
            roots[0] / arm / target / "seed42/evaluation/scores.jsonl", arm, target, 42
        )
        for arm in evaluation.ARMS
        for target in evaluation.TARGETS
    ]
    plot_part4_ablation(pd.DataFrame(pools), out)
    assert (out / "fig_part4_ablation_study.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "fig_part4_ablation_study.png").read_bytes().startswith(b"\x89PNG")
    path = roots[0] / full / "parp1/seed42/evaluation/scores.jsonl"
    path.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="found 1 unique valid"):
        evaluation.pool_metrics(path, "parp1")
