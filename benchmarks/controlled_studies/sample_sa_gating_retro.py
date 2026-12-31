"""Freeze SA gating samples and coverage before route planning."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase

HOSTS = {"GraphGA": "graph_ga", "ChemTSv2": "chemtsv2", "RationaleRL": "rationalerl"}
ARMS = ("B000", "B100")
STRATA = ("sa_lt_2.5", "sa_2.5_3.0", "sa_3.0_3.5", "sa_ge_3.5")
META = "run_id generator host arm target seed sa_gate_probability".split()
FIELDS = META + ("cohort stratum iso_smiles stripped_smiles success_index ds qed sa "
                 "N_total n_sampled inclusion_prob").split()


def scores(root, experiment, target, seed):
    return root / "runs" / experiment / target / f"seed{seed}" / "evaluation" / "scores.jsonl"


def eligible(path, cutoff):
    seen = set()
    with path.open(encoding="utf-8-sig") as stream, rdBase.BlockLogs():
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "ok":
                continue
            try:
                ds, qed, sa = (float(row[k]) for k in ("docking_affinity", "qed", "sa_raw"))
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
            if not (-30 <= ds <= 50 and 0 <= qed <= 1.001 and 0 <= sa <= 10.5):
                continue
            raw = row.get("canonical_smiles") or row.get("canonical") or row.get("smiles")
            if not isinstance(raw, str) or not raw.strip():
                continue
            try:
                mol = Chem.MolFromSmiles(raw.strip())
                if mol is None or not mol.GetNumAtoms():
                    continue
                iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                stripped = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            except (RuntimeError, ValueError, TypeError):
                continue
            if iso in seen:
                continue
            seen.add(iso)
            if ds < cutoff and qed > 0.70:
                index = sum(sa >= limit for limit in (2.5, 3.0, 3.5))
                yield dict(iso_smiles=iso, stripped_smiles=stripped, stratum=STRATA[index],
                           success_index=row.get("success_index"), ds=ds, qed=qed, sa=sa)


def draw(meta, pool, label, cap, salt):
    def rank(m):
        key = f"{meta['run_id']}|{label}|{m['iso_smiles']}|{salt}"
        return hashlib.sha256(key.encode()).digest()

    n = min(cap, len(pool))
    for mol in sorted(pool, key=rank)[:n]:
        yield dict(meta, **mol, cohort=label.split(":")[0], N_total=len(pool),
                   n_sampled=n, inclusion_prob=n / len(pool))


def reference(root, host, target, cutoff, pooled):
    counts = Counter()
    seeds = []
    for seed in (42, 43, 44):
        path = scores(root, f"{host}_pyxis_plugin", target, seed)
        if path.is_file():
            seeds.append(seed)
            counts.update(m["stratum"] for m in eligible(path, cutoff) if m["sa"] < 3)
    source = "historical_pyxis_plugin"
    if not counts:
        counts = pooled
        source = "stage02_pooled_fallback"
    a, b = (counts[s] for s in STRATA[:2])
    w1 = a / (a + b) if a + b else None
    return {"weight_source": source, "historical_seeds_available": seeds,
            "N_lt_2.5": a, "N_2.5_3.0": b, "w1": w1,
            "w2": 1.0 - w1 if w1 is not None else None}


def coverage(blocks, weights, unique):
    iso = len(unique)
    stripped = len({m["stripped_smiles"] for m in unique.values()})
    summary = dict(unique_iso_smiles=iso, unique_stripped_smiles=stripped, by_host={})
    lines = ["# Stage 02 pre-planning coverage", "",
             f"Planning union includes {iso} unique isomeric and {stripped} unique stripped SMILES.",
             "", "| Host | Arm | Completed | Empty H | Mean E | Mean H | "
             + " | ".join(STRATA) + " | Supported pairs |", "|---" * 11 + "|"]
    for host, pairs in blocks.items():
        missing = []
        for (target, seed), arms in sorted(pairs.items()):
            ref = weights[host][target]
            required = [s for s, w in zip(STRATA, (ref["w1"], ref["w2"])) if w]
            if not required or not all(arms.get(a, {}).get(s) for a in ARMS for s in required):
                missing.append(f"{target}/seed{seed}")
        supported = len(pairs) - len(missing)
        group = dict(paired_common_support=supported, total_blocks=len(pairs),
                     unsupported_blocks=missing, arms={})
        summary["by_host"][host] = group
        for arm in ARMS:
            runs = [p[arm] for p in pairs.values() if arm in p]
            n = len(runs)
            empty = sum(r["H"] == 0 for r in runs)
            e = sum(r["E"] for r in runs) / n if n else None
            h = sum(r["H"] for r in runs) / n if n else None
            nz = {s: sum(r[s] > 0 for r in runs) for s in STRATA}
            group["arms"][arm] = dict(completed_runs=n, empty_H_pools=empty,
                                      mean_N_E=e, mean_N_H=h, n_runs_with_nonzero=nz)
            means = [f"{x:.2f}" if x is not None else "NA" for x in (e, h)]
            cells = [host, arm, n, empty, *means, *nz.values(), f"{supported}/{len(pairs)}"]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(["", "SA columns count runs with nonempty strata. Both arms must cover "
                  "every positive-weight stratum for a pair to qualify.", "",
                  "## Unsupported blocks", ""])
    for host, group in summary["by_host"].items():
        lines.append(f"- {host} — " + (", ".join(group["unsupported_blocks"]) or "none"))
    return summary, "\n".join(lines) + "\n"


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--manifest-csv", "--stage02-root", "--out-dir"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--hist-plugin-root", type=Path,
                        default=Path("./data/pyxis_plugin_validation_20261207"))
    parser.add_argument("--salt", default="pyxis_agy_stage02_v1")
    args = parser.parse_args()
    blocks = defaultdict(lambda: defaultdict(dict))
    pooled = defaultdict(Counter)
    cutoffs, run_counts, samples, skipped = {}, {}, [], []
    with args.manifest_csv.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    for row in manifest:
        host = row["host"] = HOSTS[row["generator"]]
        arm, target, seed = row["arm"], row["target"], row["seed"]
        key = host, target
        cutoff = float(row["ds_cutoff"])
        if cutoffs.setdefault(key, cutoff) != cutoff or arm not in ARMS:
            raise ValueError(f"Inconsistent cutoff or unexpected arm in {row['run_id']}")
        pair = blocks[host][target, seed]
        path = scores(args.stage02_root, f"{host}_{arm}", target, seed)
        status = path.with_name("summary.json")
        if not path.is_file() or (status.is_file() and
                json.loads(status.read_text(encoding="utf-8-sig")).get("status") != "completed"):
            skipped.append(row["run_id"])
            continue
        pools = {s: [] for s in STRATA}
        for mol in eligible(path, cutoff):
            pools[mol["stratum"]].append(mol)
        hits = pools[STRATA[0]] + pools[STRATA[1]]
        counts = {s: len(pool) for s, pool in pools.items()}
        pooled[key].update(counts)
        counts.update(E=sum(counts.values()), H=len(hits))
        pair[arm] = counts
        run_counts[row["run_id"]] = dict(N=counts, n_random_H=min(40, len(hits)),
                                          n_calibrated_E={s: min(20, counts[s]) for s in STRATA})
        meta = {k: row[k] for k in META}
        samples.extend(draw(meta, hits, "random_H", 40, args.salt))
        for s, pool in pools.items():
            samples.extend(draw(meta, pool, f"calibrated_E:{s}", 20, args.salt))

    weights = defaultdict(dict)
    for (host, target), cutoff in sorted(cutoffs.items()):
        weights[host][target] = reference(args.hist_plugin_root, host, target, cutoff,
                                          pooled[host, target])
    unique = {}
    for m in samples:
        iso = m["iso_smiles"]
        record = unique.setdefault(iso, dict(iso_smiles=iso, stripped_smiles=m["stripped_smiles"],
                                             occurrences=0))
        record["occurrences"] += 1
    summary, report = coverage(blocks, weights, unique)
    summary.update(salt=args.salt, skipped_runs=skipped, run_counts=run_counts)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("frozen_weights", weights), ("coverage_summary", summary)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "samples.csv", FIELDS, samples)
    write_csv(out / "unique_to_plan.csv", ["iso_smiles", "stripped_smiles", "occurrences"],
              (unique[k] for k in sorted(unique)))
    (out / "pre_planning_coverage_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
