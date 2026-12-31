"""Analyze synthetic accessibility (SA) gating across controlled study arms."""
import argparse
import csv
import gzip
import itertools
import json
import math
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np

HOSTS = {"GraphGA": "graph_ga", "ChemTSv2": "chemtsv2", "RationaleRL": "rationalerl"}
STRATA = ("sa_lt_2p5", "sa_2p5_3", "sa_3_3p5", "sa_ge_3p5")
BINS = ("<2.0", "[2.0,2.25)", "[2.25,2.5)", "[2.5,2.75)", "[2.75,3.0)",
        "[3.0,3.25)", "[3.25,3.5)", ">=3.5")
DELTA = ("<-1.0", "[-1.0,0.0)")
METRICS = """S_std_iso_pct S_std_stripped_pct q_random_H_iso_pct q_random_H_stripped_pct
q_sa_lt_2p5_pct q_sa_2p5_3_pct q_sa_3_3p5_pct q_sa_ge_3p5_pct
solvable_strict_yield_calls_pct solvable_strict_yield_succ_pct strict_hit_calls_pct
strict_hit_succ_pct p_H_given_E_pct h_in_2p5_3_pct sa_set_changed_rate total_sa_swapped
auroc_neg_sa_iso absent_ring_pct_H macro_ge8_pct_H alert_pct_H defect_free_pct_H
mean_brics_ratio_H""".split()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            yield from csv.DictReader(f)
        else:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    return None if isinstance(x, float) and not math.isfinite(x) else x


def write(path, rows, default=()):
    fields = dict.fromkeys(k for r in rows for k in r)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields or default))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict))
                             else v for k, v in clean(row).items()})


def get(r, *keys, default=None):
    return next((r[k] for k in keys if r.get(k) not in ("", None)), default)


def flag(v):
    return str(v).lower() in ("true", "1", "yes")


def pct(z, n):
    return 100 * z / n if n else None


def avg(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return fmean(v) if v else None


def init_features(ref):
    global Chem, catalog, ring_ref_keys
    from rdkit import Chem
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
    params = FilterCatalogParams()
    for name in ("PAINS", "BRENK"):
        params.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, name))
    catalog = FilterCatalog(params)
    ring_ref_keys = set(read_json(ref))


def extract_ring_systems(mol):
    atom_rings = mol.GetRingInfo().AtomRings()
    if not atom_rings:
        return []
    systems = []
    for ring in atom_rings:
        rset = set(ring)
        merged = []
        for s in systems:
            if s & rset:
                rset |= s
            else:
                merged.append(s)
        merged.append(rset)
        systems = merged
    out = []
    for s in systems:
        atoms_keep = set(s)
        for aidx in list(s):
            atom = mol.GetAtomWithIdx(aidx)
            for b in atom.GetBonds():
                if b.GetBondTypeAsDouble() == 2.0 and not b.IsInRing():
                    other = b.GetOtherAtomIdx(aidx)
                    if mol.GetAtomWithIdx(other).GetAtomicNum() in (7, 8, 16):
                        atoms_keep.add(other)
        try:
            smi = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms_keep), canonical=True, isomericSmiles=False)
            if smi:
                out.append(smi)
        except Exception:
            pass
    return out


def features(smi):
    from rdkit import rdBase
    from rdkit.Chem import BRICS, Descriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return {"structure_valid": False}
        scaffold = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol),
                                    canonical=True, isomericSmiles=False)
        singles = sum(1 for b in mol.GetBonds() if not b.IsInRing()
                      and b.GetBondType() == Chem.BondType.SINGLE)
        macro = any(len(r) >= 8 for r in mol.GetRingInfo().AtomRings())
        alert = catalog.HasMatch(mol)
        absent = any(s not in ring_ref_keys for s in extract_ring_systems(mol))
        return dict(structure_valid=True, murcko_scaffold=scaffold, mw=float(Descriptors.MolWt(mol)),
                    brics_bond_ratio=len(list(BRICS.FindBRICSBonds(mol))) / max(1, singles),
                    macro_ge8=macro, has_pains_brenk=alert, absent_ring=absent,
                    defect_free=not (macro or alert or absent))


def window(i):
    return min(5, max(1, (int(i) - 1) // 600 + 1))


def _canon_iso(raw_smi, cache):
    if not isinstance(raw_smi, str) or not raw_smi.strip():
        return None, None
    raw = raw_smi.strip()
    if raw not in cache:
        from rdkit import Chem, rdBase

        result = (None, None)
        with rdBase.BlockLogs():
            try:
                mol = Chem.MolFromSmiles(raw)
                if mol is not None and mol.GetNumAtoms():
                    result = (Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                              Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
            except (RuntimeError, ValueError, TypeError):
                pass
        cache[raw] = result
    return cache[raw]


def load_run(folder, meta, cutoff, canon_cache):
    summary = read_json(folder / "summary.json")
    run_meta = dict(status=summary.get("status"), budget_mode=summary.get("budget_mode"),
                    sa_stream_id=summary.get("sa_stream_id"), elapsed_s=summary.get("elapsed_s"),
                    eval_dir=str(folder))
    stats = summary.get("stats", summary)
    attempts = list(records(folder / "all_attempts.jsonl"))
    first, by_success, counts = {}, {}, [0] * 5
    for i, a in enumerate(attempts, 1):
        call = int(get(a, "call_index", default=i))
        counts[window(call)-1] += 1
        raw = get(a, "iso_smiles", "canonical_smiles", "canonical", "smiles")
        a["iso_smiles"], a["stripped_smiles"] = _canon_iso(raw, canon_cache)
        if a["iso_smiles"]:
            first.setdefault(a["iso_smiles"], (call, a))
        if get(a, "success_index") is not None:
            by_success[(a.get("iso_smiles"), int(a["success_index"]))] = call
    valid = []
    successes = 0
    for i, r in enumerate(records(folder / "scores.jsonl"), 1):
        if r.get("status") != "ok":
            continue
        successes += 1
        raw = get(r, "iso_smiles", "canonical_smiles", "canonical", "smiles")
        s, stripped = _canon_iso(raw, canon_cache)
        try:
            ds = float(get(r, "docking_affinity", "ds"))
            qed = float(r["qed"])
            sa = float(get(r, "sa_raw", "sa"))
        except (TypeError, KeyError, ValueError):
            continue
        if not s or not (-30 <= ds <= 50 and 0 <= qed <= 1.001 and 0 <= sa <= 10.5):
            continue
        idx = int(get(r, "success_index", default=i))
        fallback = by_success.get((s, idx), first.get(s, (i,))[0])
        call = int(get(r, "call_index", default=fallback))
        e = ds < cutoff and qed > .70
        valid.append(dict(r, **meta, ds=ds, qed=qed, sa=sa, call_index=call,
                          iso_smiles=s, stripped_smiles=stripped,
                          is_E=e, is_H=e and sa < 3, window_600=window(call), valid_ok=True))
    unique = {}
    for r in sorted(valid, key=lambda x: (x["call_index"], int(get(x, "success_index", default=0)))):
        unique.setdefault(r["iso_smiles"], r)
    for s, (call, a) in first.items():
        if s not in unique:
            unique[s] = {**a, **meta, "call_index": call, "window_600": window(call),
                         "valid_ok": False, "is_E": False, "is_H": False}
    calls = int(get(stats, "docking_calls", default=len(attempts)))
    succ = int(get(stats, "docking_successes", default=successes))
    if calls != len(attempts):
        counts = [max(0, min(600, calls-600*i)) for i in range(4)] + [max(0, calls-2400)]
    den = dict(docking_calls=calls, docking_successes=succ,
               failed_calls=int(get(stats, "failed_calls", "docking_failures", default=calls-succ)))
    batches = [{**b, **meta} for b in records(folder / "proposals.jsonl")]
    return unique, den, counts, batches, run_meta


def proposal_stats(rows):
    n = len(rows)
    sizes = [int(get(b, "surrogate_fit_size", "fit_size", "n_fit", default=0)) for b in rows]
    cold = sum(flag(get(b, "cold_start", "is_cold_start", default=size == 0))
               for b, size in zip(rows, sizes))
    swaps = [int(get(b, "sa_swapped", "n_sa_swapped", "sa_swap_count", default=0)) for b in rows]
    changed = sum(flag(get(b, "sa_set_changed", default=s > 0)) for b, s in zip(rows, swaps))
    active = sum(flag(get(b, "sa_active", "sa_gate_active")) for b in rows)
    return dict(n_batches=n, cold_start_batches=cold, fitted_batches=n-cold,
                max_fit_size=max(sizes, default=0), sa_active_rate=active/n if n else None,
                sa_set_changed_rate=changed/n if n else None, total_sa_swapped=sum(swaps),
                mean_swapped_per_batch=avg(swaps), trap_metric_available=False)


def quality(rows, suffix):
    out = {}
    for key, label in zip(("absent_ring", "macro_ge8", "has_pains_brenk", "defect_free"),
                          ("absent_ring", "macro_ge8", "alert", "defect_free")):
        m = avg(r.get(key) for r in rows)
        out[f"{label}_pct_{suffix}"] = 100*m if m is not None else None
    for key in ("brics_bond_ratio", "mw", "ds", "sa"):
        out["mean_" + key.replace("bond_", "") + "_" + suffix] = avg(r.get(key) for r in rows)
    return out


def outcomes(rows, calls):
    e = [r for r in rows if r["is_E"]]
    h = [r for r in e if r["is_H"]]
    return dict(n_unique_ok=len(rows), n_E=len(e), n_H=len(h), strict_hit_pct=pct(len(h), calls),
                p_H_given_E_pct=pct(len(h), len(e)),
                h_in_2p5_3_pct=pct(sum(2.5 <= r["sa"] < 3 for r in h), len(h)),
                mean_sa_E=avg(r["sa"] for r in e), **quality(h, "H"))


def retro(run, samples, routes, weights, fine, molecules):
    groups = defaultdict(list)
    labels, scores, ipw = [], [], []
    crashes = missing = 0
    for sample in samples:
        cohort = get(sample, "cohort", "sample_type", "sample_set", "sampling_frame")
        if cohort not in ("random_H", "calibrated_E"):
            raise ValueError(f"Unknown sample cohort {cohort!r} in {run['run_id']}")
        s = sample["iso_smiles"]
        group = cohort
        if cohort == "calibrated_E":
            mol = molecules.get(s, {})
            sa = float(get(sample, "sa", default=mol.get("sa")))
            delta = float(get(sample, "ds", default=mol.get("ds"))) - float(run["ds_cutoff"])
            if not math.isfinite(sa) or not delta < 0:
                raise ValueError(f"Invalid calibrated_E sample {s}")
            group = STRATA[bisect_right((2.5, 3, 3.5), sa)]
        for mode, key, tag in (("isomeric", s, "iso"), ("stripped", sample["stripped_smiles"], "stripped")):
            route = routes.get((key, mode, "uspto"))
            if route is None or route["run_status"] != "ok":
                if route and route["run_status"] == "crash":
                    crashes += 1
                else:
                    missing += 1
                continue
            y = int(str(route["is_solved"]).lower() == "true")
            groups[group, tag].append(y)
            if cohort == "calibrated_E" and tag == "iso":
                labels.append(y)
                scores.append(-sa)
                ipw.append(1.0 / float(sample["inclusion_prob"]))
                bin_sa = BINS[bisect_right((2, 2.25, 2.5, 2.75, 3, 3.25, 3.5), sa)]
                for d in ("all", DELTA[int(delta >= -1)]):
                    fine[run["host"], run["arm"], bin_sa, d].append(y)
    auc = None
    if len(set(labels)) == 2:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, scores, sample_weight=ipw))
    run.update(n_route_crashes=crashes, n_route_missing=missing, auroc_neg_sa_iso=auc)
    w = [float(weights[k]) for k in ("w1", "w2")]
    run.update(w1=w[0], w2=w[1], weight_source=weights.get("weight_source"))
    for tag in ("iso", "stripped"):
        for group in ("random_H", *STRATA):
            values = groups[group, tag]
            q = pct(sum(values), len(values)) if group != "random_H" or run["n_H"] else None
            run[f"n_{group}_{tag}_ok"] = len(values)
            run[f"z_{group}_{tag}"] = sum(values)
            run[f"q_{group}_{tag}_pct"] = q
            if tag == "iso":
                run[f"n_{group}_ok"] = len(values)
                if group != "random_H":
                    run[f"q_{group}_pct"] = q
        terms = [(wi, run[f"q_{g}_{tag}_pct"]) for wi, g in zip(w, STRATA) if wi > 0]
        supported = all(q is not None for _, q in terms)
        run[f"S_supported_{tag}"] = supported
        run[f"S_std_{tag}_pct"] = sum(wi*q for wi, q in terms) if supported else None
    run["S_supported"] = run["S_supported_iso"]
    q = run["q_random_H_iso_pct"]
    for tag, key in (("calls", "docking_calls"), ("succ", "docking_successes")):
        run[f"solvable_strict_yield_{tag}_pct"] = (
            0.0 if not run["n_H"] else run["n_H"]/run[key]*q if run[key] and q is not None else None)


def signflip(values):
    observed = abs(fmean(values))
    null = [abs(fmean(a*b for a, b in zip(signs, values)))
            for signs in itertools.product((-1, 1), repeat=len(values))]
    return sum(x >= observed for x in null)/len(null)


def contrast(host, metric, blocks, targets, rng):
    groups = defaultdict(list)
    pairs = []
    for (target, seed), arms in sorted(blocks.items()):
        values, reasons = {}, []
        for arm in ("B000", "B100"):
            row = arms.get(arm)
            x = row.get(metric) if row else None
            if x is None or not math.isfinite(x):
                reason = "missing run" if not row else "undefined or nonfinite"
                if row and metric.startswith("S_std"):
                    reason = "missing positive-weight stratum"
                reasons.append(f"{arm} {reason}")
            values[arm] = x
        diff = None
        if not reasons:
            diff = values["B100"] - values["B000"]
            groups[target].append(diff)
        pairs.append(dict(target=target, seed=seed, **values, diff=diff, missing_reason=", ".join(reasons)))
    means = {t: avg(v) for t, v in groups.items()}
    estimate = avg(means.values())
    loto = {t: avg(x for k, x in means.items() if k != t) for t in targets}
    valid = [x for x in loto.values() if x is not None]
    diffs = list(itertools.chain.from_iterable(groups.values()))
    low = high = ps = pw = None
    if means:
        draws = np.zeros(10000)
        for v in groups.values():
            draws += rng.choice(v, size=(10000, len(v))).mean(axis=1)
        low, high = np.percentile(draws/len(means), [2.5, 97.5])
        ps = signflip(list(means.values()))
        pw = 1.0
        if any(diffs):
            from scipy.stats import wilcoxon
            pw = float(wilcoxon(diffs, alternative="two-sided").pvalue)
    return dict(host=host, metric=metric, n_supported_pairs=len(diffs), n_supported_targets=len(means),
                support_ok=(len(diffs) >= 12 and len(means) == 5) if metric == "S_std_iso_pct" else None,
                mean_diff=estimate, ci95_boot_low=low, ci95_boot_high=high,
                loto_min=min(valid, default=None), loto_max=max(valid, default=None),
                p_signflip=ps, p_wilcoxon=pw, target_means=means, loto=loto, pairs=pairs)


def inference(runs):
    blocks = defaultdict(lambda: defaultdict(dict))
    targets = sorted({r["target"] for r in runs})
    for r in runs:
        arms = blocks[r["host"]][r["target"], r["seed"]]
        if r["arm"] in arms:
            raise ValueError(f"Duplicate block arm {r['run_id']}")
        arms[r["arm"]] = r
    rng = np.random.default_rng(20261224)
    result = []
    for metric in METRICS:
        family = [contrast(h, metric, blocks[h], targets, rng) for h in HOSTS.values()]
        for key in ("p_signflip", "p_wilcoxon"):
            prev = 0
            for i, row in enumerate(sorted(family, key=lambda r: r[key] if r[key] is not None else 2)):
                p = row[key]
                if p is not None:
                    prev = min(1, max(prev, (3-i)*p))
                row[key+"_holm_3hosts"] = prev if p is not None else None
        result.extend(family)
    return result


def ringbreaker(path, manifest):
    groups = defaultdict(list)
    for r in records(path):
        meta = manifest.get(r.get("run_id"), {})
        host = get(r, "host", "generator", default=meta.get("host"))
        arm = get(r, "arm", default=meta.get("arm"))
        if not host or not arm:
            raise ValueError("Missing ringbreaker host/arm")
        us = flag(r["uspto_is_solved"])
        status = get(r, "rb_run_status", "ringbreaker_run_status", "rb_status", "ringbreaker_status",
                     "run_status")
        ok = status == "ok" if status else flag(r["rb_ok"])
        solved = ok and flag(get(r, "rb_is_solved", "ringbreaker_is_solved", "rb_solved", "is_solved"))
        for label in ("all", str(us).lower()):
            groups[HOSTS.get(host, host), arm, label].append((us, ok, solved))
    result = []
    for (host, arm, label), rows in sorted(groups.items()):
        u, n, z = map(sum, zip(*rows))
        result.append(dict(host=host, arm=arm, uspto_is_solved=label, n_rows=len(rows),
                           uspto_solved=u, rb_ok=n, rb_solved=z,
                           rb_rescued=sum(s and not a for a, _, s in rows),
                           uspto_rate_pct=pct(u, len(rows)), rb_rate_pct=pct(z, n)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest-csv", "stage02-root", "retro-dir", "out-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--ring-ref-json", type=Path, default=Path(
        "./data/chembl_ring_systems_500000.json"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    retro_dir, out = args.retro_dir, args.out_dir
    manifest, loaded, structures = {}, {}, {}
    batches, proposals, docked = [], [], []
    canon_cache = {}
    for r in records(args.manifest_csv):
        rid = r["run_id"]
        if rid in manifest:
            raise ValueError(f"Repeated run_id {rid}")
        r["host"] = HOSTS.get(r["generator"], r["generator"])
        manifest[rid] = r
        meta = {k: r[k] for k in ("run_id", "host", "arm", "target", "seed")}
        folder = (args.stage02_root / "runs" / f"{r['host']}_{r['arm']}" / r["target"]
                  / f"seed{r['seed']}" / "evaluation")
        mols, den, counts, ledger, run_meta = load_run(folder, meta, float(r["ds_cutoff"]), canon_cache)
        r.update(run_meta)
        structures.update(dict.fromkeys(mols))
        docked.extend(mols.values())
        prop = proposal_stats(ledger)
        for batch in ledger:
            batch.pop("raw_candidates", None)
            batch.pop("scored_outcomes", None)
        batches.extend(ledger)
        proposals.append({**meta, **prop})
        loaded[rid] = meta, mols, den, counts, prop
    if not manifest:
        parser.error("Empty manifest")
    routes = {(r["smiles"], r["stereo_mode"], r["policy_key"]): r
              for r in records(retro_dir / "routes.csv")}
    samples = defaultdict(list)
    for r in records(retro_dir / "samples.csv"):
        samples[r["run_id"]].append(r)
    weights = read_json(retro_dir / "frozen_weights.json")
    weights = weights.get("weights", weights)
    coverage = read_json(retro_dir / "coverage_summary.json")
    rb = ringbreaker(retro_dir / "ringbreaker_subset.csv", manifest)
    with ProcessPoolExecutor(args.workers, initializer=init_features,
                             initargs=(args.ring_ref_json,)) as pool:
        for s, data in zip(structures, pool.map(features, structures, chunksize=128)):
            structures[s] = data
    for r in docked:
        r.update(structures[r["iso_smiles"]])
    runs, windows = [], []
    grouped, fine = defaultdict(list), defaultdict(list)
    for rid, (meta, mols, den, counts, prop) in loaded.items():
        host, arm = meta["host"], meta["arm"]
        rows = [r for r in mols.values() if r["valid_ok"]]
        run = {**manifest[rid], **den, **prop, **outcomes(rows, den["docking_calls"]), **quality(rows, "ok")}
        run["strict_hit_calls_pct"] = run.pop("strict_hit_pct")
        run["strict_hit_succ_pct"] = pct(run["n_H"], den["docking_successes"])
        retro(run, samples[rid], routes, weights[host][meta["target"]], fine, mols)
        runs.append(run)
        for i, n in enumerate(counts, 1):
            stats = outcomes([r for r in rows if r["window_600"] == i], n)
            windows.append(dict(**meta, level="run", window_600=i, docking_calls=n, **stats))
            grouped[host, arm, i].append(stats)
    for (host, arm, i), group in sorted(grouped.items()):
        windows.append(dict(host=host, arm=arm, level="host_arm", window_600=i, n_runs=len(group),
                            **{k: avg(r[k] for r in group) for k in group[0]}))
    bins = []
    for host, arm in sorted({(r["host"], r["arm"]) for r in runs}):
        for b, d in itertools.product(BINS, ("all", *DELTA)):
            y = fine[host, arm, b, d]
            bins.append(dict(host=host, arm=arm, sa_bin=b, delta_ds_bin=d, n_ok=len(y),
                             z_iso=sum(y), solve_rate_pct=pct(sum(y), len(y))))
    contrasts = inference(runs)
    dump = dict(runs=runs, contrasts=contrasts, proposals_summary=proposals, coverage_summary=coverage,
                fine_sa_bins=bins, window_drift=windows, ringbreaker_summary=rb,
                bootstrap_seed=20261224, bootstrap_draws=10000, n_unique_smiles=len(structures))
    out.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "contrasts", "proposals_summary", "fine_sa_bins", "window_drift", "ringbreaker_summary"):
        rows = dump[name]
        if name == "contrasts":
            rows = [{k: v for k, v in r.items() if k != "pairs"} for r in rows]
        write(out / (name+".csv"), rows, ("host", "arm", "uspto_is_solved", "n_rows", "uspto_solved",
                                          "rb_ok", "rb_solved", "rb_rescued", "uspto_rate_pct", "rb_rate_pct"))
    write(out / "proposals.csv.gz", batches, proposals[0].keys())
    write(out / "docked.csv.gz", docked, ("run_id", "iso_smiles", "valid_ok"))
    with (out / "stage02_analysis_dump.json").open("w", encoding="utf-8") as f:
        json.dump(clean(dump), f, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
