"""Audit the nine PARP1 smoke evaluations for SA gating."""
import argparse
import json
from pathlib import Path

HOSTS = ("graph_ga", "chemtsv2", "rationalerl")
ARMS = {"B000": 0., "B050": .5, "B100": 1.}
METRICS = ("n_batches", "cold_start_batches", "fitted_batches", "max_fit_size",
           "sa_active_rate", "sa_set_changed_rate", "total_sa_swapped", "strict_hits", "P(H|E)")


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hit_metrics(scores, summary):
    eligible = [s for s in scores if s.get("docking_affinity", s.get("ds", 0)) < -10
                and s["qed"] > .70]
    if eligible:
        hits = sum(s["sa_raw"] < 3 for s in eligible)
        return hits, hits / len(eligible)
    if all("docking_affinity" in s or "ds" in s for s in scores):
        return 0, None
    stats = summary.get("stats", summary)
    return stats.get("strict_hits", summary.get("strict_hits")), summary.get("P(H|E)", stats.get("P(H|E)"))


def audit(root, host, arm, budget):
    name = f"{host}_{arm}"
    directory = root / "runs" / name / "parp1/seed901/evaluation"
    errors = []
    result = dict(run=name, errors=errors, first_draw=None)

    def check(ok, message):
        if not ok:
            errors.append(message)

    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        stats = summary.get("stats", summary)
        p = ARMS[arm]
        check(summary["status"] == "completed", "incomplete status")
        check(stats["docking_successes"] == budget, "wrong success count")
        check(summary["sa_gate_probability"] == p, "wrong probability")
        check(summary["sa_stream_id"] == f"{host}:parp1:inst0", "wrong stream ID")

        attempts = records(directory / "all_attempts.jsonl")
        canon = [r.get("canonical_smiles") or r.get("canonical") or r.get("smiles") for r in attempts]
        check(all(isinstance(s, str) and s.strip() for s in canon)
              and len(set(canon)) == len(attempts) == stats["docking_calls"], "canonical SMILES or call count")
        scores = records(directory / "scores.jsonl")
        check(len(scores) == budget, "wrong score count")
        check(sorted(s["success_index"] for s in scores) == list(range(1, budget + 1)), "success indices")
        result["strict_hits"], result["P(H|E)"] = hit_metrics(scores, summary)

        events = records(directory / "proposals.jsonl")
        n = len(events)
        if not n:
            raise ValueError("empty proposals.jsonl")
        draws = [e["sa_draw"] for e in events]
        active = [e["sa_active"] for e in events]
        keys = [e["batch_key"] for e in events]
        numbers = [e["batch_no"] for e in events]
        check(all(keys) and len(set(keys)) == n, "missing or duplicate batch key")
        check(len(set(numbers)) == n and 0 in numbers, "duplicate batch number or missing batch zero")
        if numbers.count(0) == 1:
            result["first_draw"] = draws[numbers.index(0)]
        check(all(type(d) in (int, float) and 0 <= d < 1 for d in draws)
              and len(set(draws)) == n, "invalid or repeated SA draw")
        check(all(flag is (draw < p) for flag, draw in zip(active, draws)), "SA trigger mismatch")
        if p == .5:
            check(0 < sum(active) < n, "no trigger variation")
        check(all(e["trap_metric_available"] is False and e["traps_intercepted"] is None
                  for e in events), "unexpected trap metrics")
        sizes = [(e["k_select"], e["n_selected"]) for e in events]
        if host == "graph_ga":
            steps = [e.get("step", e["batch_no"]) for e in events]
            check(len(set(steps)) == n, "multiple draws per generation")
            k, selected = sizes[-1]
            check(all(pair == (64, 64) for pair in sizes[:-1]) and 0 < selected <= k <= 64,
                  "GraphGA generation size")
        else:
            check(all(k == 1 and 0 <= selected <= 1 for k, selected in sizes), "single selection")
        fit = max(e["surrogate_fit_size"] for e in events)
        check(fit >= 200, "fit size below 200")
        cold = sum(e.get("cold_start", e["surrogate_fit_size"] == 0) for e in events)
        result.update(n_batches=n, cold_start_batches=cold, fitted_batches=n - cold,
                      max_fit_size=fit, sa_active_rate=sum(active) / n,
                      sa_set_changed_rate=sum(e["sa_set_changed"] for e in events) / n,
                      total_sa_swapped=sum(e["sa_swapped"] for e in events))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(f"{type(exc).__name__} {exc}")
    result["passed"] = not errors
    return result


def markdown(report):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return "—" if value is None else str(value).replace("|", "\\|")

    columns = ("run", "passed", *METRICS)
    rows = [columns, ["---"] * len(columns)]
    rows.extend([r.get(c) for c in columns] for r in report["runs"])
    verdict = "PASS" if report["passed"] else "FAIL"
    lines = [f"# Stage 02 smoke audit — {verdict}", ""]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    lines.extend(["", "## Shared batch-zero draws", ""])
    for host, ok in report["cross_arm"].items():
        lines.append(f"- {host} {'PASS' if ok else 'FAIL'}")
    for r in report["runs"]:
        if r["errors"]:
            lines.append(f"\n**{r['run']}** " + ". ".join(r["errors"]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--smoke-root", "--out-json", "--out-md"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--expected-budget", type=int, default=240)
    a = parser.parse_args()
    runs, cross = [], {}
    for host in HOSTS:
        group = [audit(a.smoke_root, host, arm, a.expected_budget) for arm in ARMS]
        runs.extend(group)
        draws = [r["first_draw"] for r in group]
        cross[host] = draws[0] is not None and draws[0] == draws[1] == draws[2]
    passed = all(r["passed"] for r in runs) and all(cross.values())
    report = dict(passed=passed, expected_budget=a.expected_budget, runs=runs, cross_arm=cross)
    for path, content in [(a.out_json, json.dumps(report, indent=2) + "\n"), (a.out_md, markdown(report))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
