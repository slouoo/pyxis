"""A strictly budgeted pool scored by the existing Benchmark5 JSONL oracle."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from pyxis.config import SERVER_FRAGMENT_MORL


class DockingRun:
    def __init__(self, root: Path, arm: str, target: str, seed: int, budget: int,
                 workers: int, python: Path, runtime: Path = SERVER_FRAGMENT_MORL / "runtime"):
        if budget < 1 or workers < 1:
            raise ValueError("The docking budget and worker count must be positive")
        self.directory = root.resolve() / "runs" / arm / target / f"seed{seed}" / "evaluation"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.directory / "summary.json"
        self.scores_path = self.directory / "scores.jsonl"
        self.arm, self.target, self.seed = arm, target, seed
        self.budget, self.workers = budget, workers
        self.python, self.runtime = python.absolute(), runtime.resolve()
        self.rows = []
        self.seen = set()
        self.calls = 0
        self.process = None
        self.completed = False

    @property
    def remaining(self):
        return self.budget - len(self.rows)

    def __enter__(self):
        import fcntl

        self.lock = (self.directory / ".run.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.summary_path.exists():
                summary = json.loads(self.summary_path.read_text())
                if summary["status"] != "completed" or summary["stats"]["docking_successes"] != self.budget:
                    raise ValueError(f"Use a separate output root for a different budget: {self.directory}")
                with self.scores_path.open() as scores:
                    if sum(1 for _ in scores) != self.budget:
                        raise ValueError(f"Incomplete score file: {self.scores_path}")
                self.completed = True
                return self
            env = os.environ.copy()
            env.update(BENCHMARK5_RUNTIME=str(self.runtime), CUDA_VISIBLE_DEVICES="",
                       PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                       PATH=str(self.python.parent) + os.pathsep + env["PATH"],
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            self.started = time.perf_counter()
            self.process = subprocess.Popen(
                [str(self.python), "-u", "-m", "benchmarks.baselines.common_dock",
                 "--target", self.target, "--workers", str(self.workers), "--docking-cpu", "1",
                 "--docking-seed", str(self.seed)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
            )
        except BaseException:
            self.lock.close()
            raise
        return self

    def score(self, smiles, stage: str, step: int):
        """Return the ordered, scored prefix. Even a final parallel batch cannot exceed the budget."""
        records = []
        smiles = list(smiles)
        while len(records) < len(smiles) and self.remaining:
            batch = smiles[len(records):len(records) + self.remaining]
            self.process.stdin.write(json.dumps({"op": "score", "smiles": batch}) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("The docking daemon exited during scoring")
            response = json.loads(line)
            result = response["records"]
            if len(result) != len(batch):
                raise RuntimeError("The oracle returned a different number of records than requested")
            self.calls = response["docking_calls"]
            records.extend(result)
            for rec in result:
                if rec["status"] == "ok" and rec["smiles"] not in self.seen:
                    self.seen.add(rec["smiles"])
                    self.rows.append(dict(rec, success_index=len(self.rows) + 1, stage=stage, step=step))
        return records

    def finish(self, **method_metadata):
        if self.remaining:
            raise RuntimeError(f"Pool is short by {self.remaining} successfully docked structures")
        summary = dict(status="completed", arm=self.arm, target=self.target, seed=self.seed,
                       elapsed_s=round(time.perf_counter() - self.started, 3),
                       stats={"docking_calls": self.calls, "docking_successes": len(self.rows)},
                       dock_workers=self.workers, runtime=str(self.runtime), **method_metadata)
        with self.scores_path.with_suffix(".jsonl.tmp").open("w") as stream:
            for row in self.rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.scores_path.with_suffix(".jsonl.tmp").replace(self.scores_path)
        self.summary_path.with_suffix(".json.tmp").write_text(json.dumps(summary, indent=2, allow_nan=False))
        self.summary_path.with_suffix(".json.tmp").replace(self.summary_path)
        print(f"[{self.arm}/{self.target}] {len(self.rows)} unique in {summary['elapsed_s']} s", flush=True)

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.process:
                # EOF is the daemon's normal shutdown path, including on an interrupted run.
                try:
                    self.process.stdin.close()
                except BrokenPipeError:
                    pass
                self.process.stdout.close()
                self.process.wait()
        finally:
            self.lock.close()
