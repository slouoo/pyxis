"""Regression checks for Extra10 geometry and mixed Benchmark5/Extra10 runs."""
import sys
from unittest.mock import Mock

import pytest

from pyxis import config
from pyxis.model import extra10_lora_train
from pyxis.search import runner


def test_extra10_geometry_and_search_config(tmp_path, monkeypatch):
    expected = {
        "esr1": ([-0.641, 52.441, 22.856], [20.35, 20.0, 21.539]),
        "pparg": ([17.388, 19.158, 14.672], [20.0, 20.0, 21.402]),
        "brd4": ([29.804, 16.245, -2.029], [20.0, 20.0, 20.0]),
        "mdm2": ([43.708, 12.329, 31.502], [20.0, 20.0, 22.402]),
        "bace1": ([10.326, -17.643, 8.308], [20.0, 21.522, 20.0]),
        "hsd11b1": ([-8.99, 57.064, 13.147], [21.907, 20.0, 20.0]),
        "hsp90a": ([76.035, -26.188, 62.217], [20.0, 20.0, 20.0]),
        "sert": ([33.062, 182.505, 143.19], [22.205, 20.0, 20.0]),
        "oprm1": ([138.466, 125.545, 133.617], [20.0, 20.0, 20.0]),
        "cb1": ([42.133, 29.135, 319.975], [20.0, 20.0, 22.364]),
    }
    assert len(config.EXTRA10_TARGETS) == 10
    assert config.EXTRA10_TARGETS == list(expected)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "EXTRA10_RECEPTOR_DIR", tmp_path)
    for target, (center, size) in expected.items():
        geometry = config.get_extra10_target_geometry(target, ".")
        assert geometry == {
            "receptor_file": str(tmp_path / f"{target}.pdbqt"), "box_center": center, "box_size": size,
        }
        assert runner._build_scoring_config(target)["target_geometry"] == geometry
    for target in config.BENCHMARK5_TARGETS:
        assert "target_geometry" not in runner._build_scoring_config(target)
    with pytest.raises(ValueError):
        config.get_extra10_target_geometry("unknown")


def test_mixed_lora_roots(tmp_path, monkeypatch):
    roots = {"parp1": tmp_path / "benchmark5", "esr1": tmp_path / "extra10"}
    monkeypatch.setattr(runner, "SERVER_BENCHMARK5_LORA_ROOT", roots["parp1"])
    monkeypatch.setattr(runner, "SERVER_EXTRA10_LORA_ROOT", roots["esr1"])
    for target, root in roots.items():
        train_dir = root / target / "42"
        train_dir.mkdir(parents=True)
        (train_dir / "adapter_group_0511.pt").touch()
    surrogate = Mock(return_value=(None, {}))
    launch = Mock()
    monkeypatch.setattr(runner, "train_surrogate_from_training_scores", surrogate)
    monkeypatch.setattr(runner, "build_own_training_static_prefixes", Mock())
    monkeypatch.setattr(runner, "_ensure_imports", lambda: {"shared": Mock()})
    monkeypatch.setattr(runner, "_preload_parent", Mock())
    monkeypatch.setattr(runner, "_run_search_jobs", launch)
    runner.run_benchmark5_experiment(tmp_path / "out", list(roots), arms=["part1_v23_feasible_gated"])
    jobs = launch.call_args.args[1]
    assert [job["target"] for job in jobs] == list(roots)
    for job, call in zip(jobs, surrogate.call_args_list, strict=True):
        target = job["target"]
        train_dir = roots[target] / target / "42"
        assert call.args[0] == train_dir / "scores.jsonl"
        assert job["adapter_path"] == str(train_dir / "adapter_group_0511.pt")


def test_extra10_training_defaults(tmp_path, monkeypatch):
    train = Mock()
    monkeypatch.setattr(extra10_lora_train, "train", train)
    monkeypatch.setattr(sys, "argv", ["train", "--target", "esr1", "--seed", "42", "--output-dir", str(tmp_path)])
    extra10_lora_train.main()
    args = train.call_args.args[0]
    assert args.receptor_dir == config.EXTRA10_RECEPTOR_DIR
    assert (args.groups, args.hv_switch, args.group_size) == (512, 384, 8)
    assert (args.exhaustiveness, args.docking_workers, args.docking_cpu, args.timeout_dock) == (1, 8, 1, 60)
    assert args.weights == [0.75, 0.20, 0.05]
    assert (args.qed_threshold, args.sa_threshold) == (0.5, 5.0)
