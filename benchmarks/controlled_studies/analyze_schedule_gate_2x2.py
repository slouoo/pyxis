"""Analyze the 2 x 2 schedule and gate experiment."""
import argparse
import csv
import dataclasses
import gzip
import importlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARMS = {a: "ablation_agy_" + a.lower() for a in ("A00", "A01", "A10", "A11")}
TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
SEEDS = (45, 46, 47, 48, 49)
N = 3000
METRICS = """strict_hit_rate_pct strict_yield_per_call_pct standard_hit_rate_pct
docking_pass_rate_pct strict_feasibility_rate_pct top5pct_strict_ds mean_ds
cum_strict_hit_auc slots_to_first_strict_hit unique_strict_scaffolds
independent_butina_clusters top100_butina_clusters top100_defect_free_pct
docking_calls elapsed_s br_d2_revisit_rate_pct br_d2_recovery_rate_pct
br_d2_recovered_per_1k br_d1_recovery_rate_pct br_d3_recovery_rate_pct
br_nd2_recovery_rate_pct""".split()
WEIGHTS = {
    "A11_minus_A01": (0, -1, 0, 1),
    "interaction_SxG": (1, -1, -1, 1),
    "A11_minus_A10": (0, 0, -1, 1),
    "A01_minus_A00": (-1, 1, 0, 0),
    "A10_minus_A00": (-1, 0, 1, 0),
}
DOCK = """run_id arm target seed success_index calls_at_commit epoch_at_reserve
parallel_tree iso_smiles ds ds_cutoff qed sa is_strict_hit is_standard_hit murcko_scaffold""".split()
BRANCH = """run_id arm target seed depth_def tree_id cycle node_id parent_node_id d
node_depth H lambda partial_smiles first_visit_slot first_return_val first_ds first_qed
first_sa first_strict_infeasible first_strict_hit revisited revisit_count
descendant_strict_hit_count subsequent_strict_hit first_descendant_strict_hit_slot
descendant_unique_scaffolds""".split()


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    return None if isinstance(x, float) and not math.isfinite(x) else x


def dump(path, data):
    with path.open("w", encoding="utf8") as f:
        json.dump(clean(data), f, indent=2, allow_nan=False, default=str)


def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def writer(f, fields):
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return w


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer(f, list(rows[0])).writerows(clean(rows))


def config_defaults(root):
    sys.path.insert(0, str(root.resolve()))
    for module in ("pyxis.config", "config", "part1_config", "part1.config", "core.config", "part1"):
        try:
            cls = getattr(importlib.import_module(module), "Part1Config", None)
        except ModuleNotFoundError as exc:
            if exc.name not in (module, module.split(".")[0]):
                raise
            continue
        if cls:
            obj = cls()
            values = dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else vars(obj)
            return json.loads(json.dumps(values, default=str))
    raise ImportError(f"Cannot locate Part1Config under {root}")


def initialize(ref):
    global Chem, DataStructs, MurckoScaffold, Butina, fpgen, catalog, rings
    from rdkit import Chem, DataStructs, rdBase
    rdBase.DisableLog("rdApp.*")
    from rdkit.Chem import FilterCatalog, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.ML.Cluster import Butina
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    params = FilterCatalog.FilterCatalogParams()
    for name in ("PAINS", "BRENK"):
        params.AddCatalog(getattr(params.FilterCatalogs, name))
    catalog = FilterCatalog.FilterCatalog(params)
    data = json.loads(ref.read_text(encoding="utf8"))
    if isinstance(data, dict):
        data = data.get("ring_systems", data.get("rings", data))
    rings = {r["smiles"] if isinstance(r, dict) else r for r in data}
    if not rings:
        raise ValueError("Empty ring reference")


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


def defects(mol):
    systems = set(extract_ring_systems(mol))
    return (bool(systems - rings), any(len(r) >= 8 for r in mol.GetRingInfo().AtomRings()),
            catalog.HasMatch(mol))


def clusters(fps):
    if not fps:
        return 0
    distances = np.empty(len(fps) * (len(fps) - 1) // 2)
    for i in range(1, len(fps)):
        distances[i*(i-1)//2:i*(i+1)//2] = DataStructs.BulkTanimotoSimilarity(
            fps[i], fps[:i], returnDistance=True)
    return len(Butina.ClusterData(distances, len(fps), 0.60, isDistData=True))


def num(x):
    return float(x) if x is not None else math.nan


def values(r):
    return (num(r.get("docking_affinity", r.get("ds"))), num(r.get("qed")),
            num(r.get("sa_raw", r.get("sa"))))


def feasible(r):
    return bool(r and r.get("status") == "ok" and
                r.get("predicted_docking_affinity") is not None and
                num(r.get("qed")) > .70 and num(r.get("sa_raw")) < 3)


def pct(k, n):
    return 100 * k / n if n else None


def branches(folder, base, lookup, by_slot, audit, cutoff, successes):
    rows = []
    counts = Counter()
    progressive = base["arm"] in ("A10", "A11")
    gated = base["arm"] in ("A01", "A11")
    for path in sorted((folder / "proposals").glob("*.jsonl")):
        tree = int(path.stem)
        seen, active = set(), defaultdict(list)
        running = 0
        for e in lines(path):
            kind = e.get("event", e.get("event_type", e.get("type")))
            if kind == "selection" and gated:
                counts["selections"] += 1
                preds = e["predictions"]
                idx = e.get("selected_index")
                if any(map(feasible, preds)):
                    counts["gate_opportunities"] += 1
                    if not (type(idx) is int and 0 <= idx < len(preds) and feasible(preds[idx])):
                        counts["gate_violations"] += 1
            if kind != "score_return":
                continue
            counts["returns"] += 1
            d, nd = e["cur_step"], e["node_depth"]
            lam = num(e.get("penalty_scale"))
            shallow = not e["is_terminal"] and d <= 3
            if not (.05 <= lam <= 1 and (not shallow or lam < 1) if progressive else lam == 1):
                counts["penalty_violations"] += 1
            r = e["record"]
            ok = r["status"] == "ok"
            slot = r.get("success_index")
            unique = ok and not r.get("cache_hit")
            if type(slot) is not int and unique:
                slot = lookup.get((tree, r.get("smiles")))
            if type(slot) is int and slot > N:
                continue
            if type(slot) is int and 1 <= slot <= N:
                running = max(running, slot)
            elif not unique and slot is None:
                epoch = r.get("epoch_at_reserve")
                c = min(4, max(0, epoch if type(epoch) is int else (running-1)//600))
                running = slot = min(600*c+600, max(600*c+1, running))
                counts["estimated_slots"] += 1
            else:
                counts["unresolved_slots"] += 1
                continue
            c = (slot-1)//600
            node = str(e["node_id"])
            ds, q, sa = values(r)
            good = ok and q > .70 and sa < 3
            hit = good and ds < cutoff
            # Traverse exact hyphen-delimited ancestors, including the node itself.
            ancestor = node
            while ancestor:
                for b in active.get((c, ancestor), ()):
                    if 0 < slot - b["first_visit_slot"] <= 300:
                        b["revisit_count"] += 1
                        if hit:
                            b["descendant_strict_hit_count"] += 1
                            key = "first_descendant_strict_hit_slot"
                            b[key] = min(b[key] or slot, slot)
                            if unique and slot in by_slot:
                                sc = by_slot[slot]["murcko_scaffold"]
                            else:
                                try:
                                    sc = MurckoScaffold.MurckoScaffoldSmiles(smiles=r["smiles"])
                                except Exception:
                                    sc = ""
                            b["_sc"].add(sc)
                ancestor = ancestor.rpartition("-")[0]
            for label, match in (("d2", d == 2), ("d1", d == 1), ("d3", d == 3), ("nd2", nd == 2)):
                key = (label, c, node)
                if not match or key in seen:
                    continue
                seen.add(key)
                if slot > 600*c+300:
                    continue
                b = dict(base, depth_def=label, tree_id=tree, cycle=c, node_id=node,
                         parent_node_id=e.get("parent_node_id"), d=d, node_depth=nd,
                         H=e.get("prefix_heavy_atoms"), partial_smiles=e.get("partial_smiles"),
                         first_visit_slot=slot, first_return_val=e.get("mcts_reward"),
                         first_ds=ds, first_qed=q, first_sa=sa, first_strict_infeasible=not good,
                         first_strict_hit=hit, revisit_count=0, descendant_strict_hit_count=0,
                         first_descendant_strict_hit_slot=None, _sc=set(),
                         _prefix=e.get("prefix_sentence") or e.get("partial_smiles") or node)
                b["lambda"] = lam
                active[c, node].append(b)
                rows.append(b)
    for b in rows:
        b.pop("_prefix")
        b.update(revisited=bool(b["revisit_count"]), subsequent_strict_hit=bool(
            b["descendant_strict_hit_count"]), descendant_unique_scaffolds=len(b.pop("_sc")))
    audit.update(counts)
    for key in ("gate_violations", "penalty_violations", "unresolved_slots"):
        audit[key] = counts[key]
        if counts[key]:
            audit["errors"].append(key)
    if not counts["returns"] or (gated and not counts["selections"]):
        audit["errors"].append("missing proposal events")
    metrics = {}
    for label in ("d2", "d1", "d3", "nd2"):
        group = [b for b in rows if b["depth_def"] == label]
        early = [b for b in group if b["first_strict_infeasible"]]
        n = len(early)
        recovered = sum(b["subsequent_strict_hit"] for b in early)
        metrics[f"br_{label}_recovery_rate_pct"] = pct(recovered, n)
        if label == "d2":
            metrics.update(br_d2_n_registered=len(group), br_d2_n_early_infeasible=n,
                           br_d2_revisit_rate_pct=pct(sum(b["revisited"] for b in early), n),
                           br_d2_recovered_per_1k=1000*recovered/successes if successes else None,
                           br_d2_mean_desc_scaffolds=sum(b["descendant_unique_scaffolds"]
                                                        for b in early)/n if n else None)
    return metrics, [b for b in rows if b["depth_def"] != "nd2"]


def process(job):
    base, folder, cutoff = job
    from rdkit.Chem import Descriptors
    s = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    trees = list(lines(folder / "trees.jsonl"))
    failed = sum(bool(t.get("failed") or t.get("status") in ("failed", "error")
                      or t.get("success") is False) for t in trees)
    st = s.get("stats", s)
    calls = st["docking_calls"]
    successes = st["docking_successes"]
    cache_hits = st.get("cache_hits", 0)
    failed_calls = st.get("failed_calls", calls - successes)
    scores = list(lines(folder / "scores.jsonl"))
    bad = sum(not -30 <= values(r)[0] <= 50 for r in scores
              if r["status"] == "ok" or r.get("docking_affinity", r.get("ds")) is not None)
    raw = sorted((r for r in scores if r["status"] == "ok"), key=lambda r: r["success_index"])
    lookup, dock, seen, strict, mw = {}, [], set(), [], []
    for r in raw:
        tree = r.get("parallel_tree", r.get("tree_id"))
        slot = r["success_index"]
        tree_int = int(str(tree).split(":")[-1])
        lookup.setdefault((tree_int, r["smiles"]), slot)
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            continue
        iso = Chem.MolToSmiles(mol, isomericSmiles=True)
        if iso in seen or len(dock) >= N:
            continue
        seen.add(iso)
        ds, q, sa = values(r)
        hit = ds < cutoff and q > .7 and sa < 3
        row = dict(base, success_index=slot, calls_at_commit=r["calls_at_commit"],
                   epoch_at_reserve=r.get("epoch_at_reserve"), parallel_tree=tree,
                   iso_smiles=iso, ds=ds, ds_cutoff=cutoff, qed=q, sa=sa, is_strict_hit=hit,
                   is_standard_hit=ds < cutoff and q > .5 and sa < 5,
                   murcko_scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        dock.append(row)
        mw.append(Descriptors.MolWt(mol))
        if hit:
            strict.append((ds, iso, mol, fpgen.GetFingerprint(mol)))
    n, k = len(dock), len(strict)
    cfg = s.get("config", {})
    audit = dict(base, errors=[], invalid_ds=bad, failed_trees=failed, status=s.get("status"),
                 asset_seed=s.get("asset_seed", cfg.get("asset_seed")),
                 n_valid_scored=n, n_unique=n,
                 part1_cfg=s.get("part1_cfg", cfg.get("part1_cfg")))
    checks = dict(status=audit["status"] == "completed", asset_seed=audit["asset_seed"] == 42,
                  scored=(n == N and successes >= N), ds=not bad,
                  trees=bool(trees) and not failed and not s.get("failed_trees"),
                  slots=(n == N and dock[0]["success_index"] > 0 and
                         all(a["success_index"] < b["success_index"] for a, b in zip(dock, dock[1:]))))
    audit["errors"].extend(key for key, passed in checks.items() if not passed)
    hits = [r for r in dock if r["is_strict_hit"]]
    flags = np.array([r["is_strict_hit"] for r in dock], dtype=int)
    standard = sum(r["is_standard_hit"] for r in dock)
    top = sorted(strict, key=lambda x: x[:2])[:100]
    defects_top = np.array([defects(x[2]) for x in top], dtype=bool).reshape(-1, 3)
    feasible_ds = [r["ds"] for r in dock if r["qed"] > .70 and r["sa"] < 3.0]
    best = sorted(feasible_ds)[:math.ceil(0.05 * n)]
    run = dict(base, ds_cutoff=cutoff, n_raw_ok=len(raw), n_valid_scored=n,
               docking_calls=calls, docking_successes=successes, cache_hits=cache_hits,
               failed_calls=failed_calls, elapsed_s=s["elapsed_s"],
               trees_run=s.get("trees_run", len(trees)), failed_trees=failed, n_strict_hits=k,
               strict_hit_rate_pct=pct(k, n), strict_yield_per_call_pct=pct(k, calls),
               n_standard_hits=standard, standard_hit_rate_pct=pct(standard, n),
               docking_pass_rate_pct=pct(sum(r["ds"] < cutoff for r in dock), n),
               strict_feasibility_rate_pct=pct(len(feasible_ds), n),
               top5pct_strict_ds=np.mean(best) if best else None, mean_mw=np.mean(mw) if n else None,
               cum_strict_hit_auc=flags.cumsum().mean()/n if n else None,
               slots_to_first_strict_hit=hits[0]["success_index"] if k else n,
               calls_to_first_strict_hit=hits[0]["calls_at_commit"] if k else calls,
               first_hit_right_censored=not k,
               unique_strict_scaffolds=len({r["murcko_scaffold"] for r in hits}),
               independent_butina_clusters=clusters([x[3] for x in strict]),
               top100_butina_clusters=clusters([x[3] for x in top]),
               top100_n_strict=len(top), top100_shortfall=max(0, 100-k),
               top100_defect_free_pct=pct(int((~defects_top.any(axis=1)).sum()), len(top)))
    for j, key in enumerate(("absent_ring", "macro_ge8", "alert")):
        run[f"top100_{key}_pct"] = pct(int(defects_top[:, j].sum()), len(top))
    for key in ("ds", "qed", "sa"):
        run["mean_"+key] = np.mean([r[key] for r in dock]) if n else None
    for i in range(10):
        run[f"strict_hits_chunk_{i+1}"] = int(flags[i*300:(i+1)*300].sum())
    metrics, rows = branches(folder, base, lookup, {r["success_index"]: r for r in dock},
                             audit, cutoff, successes)
    run.update(metrics)
    return run, audit, dock, rows


def audit_configs(records, defaults):
    allowed = {"arm_name", "early_penalty_floor", "feasible_rollout_gating"}
    configs = {}
    for a in records:
        if not isinstance(a["part1_cfg"], dict):
            a["errors"].append("missing part1_cfg")
        effective = {**defaults, **(a["part1_cfg"] or {})}
        configs[a["target"], a["seed"], a["arm"]] = effective
        a["default_diff"] = {k: v for k, v in effective.items()
                             if k not in defaults or defaults[k] != v}
    for a in records:
        t, seed, arm = a["target"], a["seed"], a["arm"]
        cfg = configs[t, seed, arm]
        ref = configs[t, seed, "A11"]
        diff = {k for k in cfg.keys() | ref.keys()
                if k not in cfg or k not in ref or cfg[k] != ref[k]}
        a["a11_diff"] = sorted(diff)
        a["errors"].extend(sorted(diff - allowed))
        expected = dict(delayed_penalty_enabled=True, proposal_count=12,
                        early_penalty_floor=1.0 if arm in ("A00", "A01") else .05,
                        feasible_rollout_gating=arm in ("A01", "A11"))
        for key, v in expected.items():
            if cfg.get(key) != v or (isinstance(v, bool) and cfg[key] is not v):
                a["errors"].append(key)


def contrasts(runs):
    from scipy import stats
    index = {(r["target"], r["seed"], r["arm"]): r for r in runs}
    rng = np.random.default_rng(20261224)
    draws = rng.integers(0, 5, size=(10000, 5, 5))
    signs = np.array(list(itertools.product((-1, 1), repeat=5)))
    rows = []
    for metric in METRICS:
        family = []
        for name, weights in WEIGHTS.items():
            y = np.array([[sum(w*num(index[t, s, a][metric])
                               for a, w in zip(ARMS, weights) if w)
                           for s in SEEDS] for t in TARGETS])
            row = dict(metric=metric, contrast=name, n_pairs=int(np.isfinite(y).sum()),
                       grand_mean=None, t95_low=None, t95_high=None, bootstrap_low=None,
                       bootstrap_high=None, loto_min=None, loto_max=None, sign_flip_p=None,
                       wilcoxon_p=None, holm_p=None)
            rows.append(row)
            family.append(row)
            for t, z in zip(TARGETS, y):
                row.update({t+"_mean": z.mean(), t+"_sd": z.std(ddof=1),
                            t+"_min": z.min(), t+"_max": z.max(), "omit_"+t: None})
            if not np.isfinite(y).all():
                continue  # Never silently reduce the confirmatory block set.
            means = y.mean(axis=1)
            grand = means.mean()
            half = stats.t.ppf(.975, 4)*stats.sem(means)
            boot = y[np.arange(5)[:, None], draws].mean(axis=(1, 2))
            low, high = np.percentile(boot, [2.5, 97.5])
            loto = [np.delete(means, i).mean() for i in range(5)]
            perm = abs((signs*means).sum(axis=1))
            row.update(grand_mean=grand, t95_low=grand-half, t95_high=grand+half,
                       bootstrap_low=low, bootstrap_high=high, loto_min=min(loto),
                       loto_max=max(loto), sign_flip_p=np.mean(perm >= abs(means.sum())),
                       wilcoxon_p=stats.wilcoxon(y.ravel()).pvalue if y.any() else 1.)
            row.update({"omit_"+t: m for t, m in zip(TARGETS, loto)})
        if all(r["sign_flip_p"] is not None for r in family[:2]):
            a, b = sorted(family[:2], key=lambda r: r["sign_flip_p"])
            a["holm_p"] = min(1., 2*a["sign_flip_p"])
            b["holm_p"] = max(a["holm_p"], b["sign_flip_p"])
    return rows


def jobs(args):
    with args.manifest_csv.open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    expected = set(itertools.product(ARMS, TARGETS, SEEDS))
    ids = set()
    for r in manifest:
        native = r["native_arm"]
        arm = next((a for a in ARMS if ARMS[a] == native), None)
        t, seed = r["target"], int(r["seed"])
        key = arm, t, seed
        if (key not in expected or r["run_id"] in ids or not r["run_id"]
                or not math.isfinite(float(r["ds_cutoff"]))):
            raise ValueError(f"Unexpected or duplicate manifest entry: {r}")
        expected.remove(key)
        ids.add(r["run_id"])
        folder = args.stage03_root / "runs" / native / t / f"seed{seed}" / "evaluation"
        yield dict(run_id=r["run_id"], arm=arm, target=t, seed=seed), folder, float(r["ds_cutoff"])
    if expected:
        raise ValueError(f"Missing blocks: {sorted(expected)}")


def branch_summary(runs):
    rows = []
    for arm in ARMS:
        for target in (*TARGETS, "overall"):
            group = [r for r in runs if r["arm"] == arm and target in ("overall", r["target"])]
            result = dict(arm=arm, target=target, n_runs=len(group))
            for key in group[0]:
                if key.startswith("br_"):
                    vals = [r[key] for r in group if r[key] is not None]
                    result[key+"_n"] = len(vals)
                    result[key+"_mean"] = np.mean(vals) if vals else None
                    result[key+"_sd"] = np.std(vals, ddof=1) if len(vals)>1 else None
            rows.append(result)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest-csv", "stage03-root", "out-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--ring-ref-json", type=Path, default=Path(
        "./data/chembl_ring_systems_500000.json"))
    p.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    work = list(jobs(args))
    defaults = config_defaults(args.code_root)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    runs, audits = [], []
    with gzip.open(out/"docked.csv.gz", "wt", newline="", encoding="utf8") as df, \
            gzip.open(out/"branches.csv.gz", "wt", newline="", encoding="utf8") as bf, \
            ProcessPoolExecutor(args.workers, initializer=initialize,
                                initargs=(args.ring_ref_json,)) as pool:
        dw, bw = writer(df, DOCK), writer(bf, BRANCH)
        for run, audit, dock, rows in pool.map(process, work):
            runs.append(run)
            audits.append(audit)
            dw.writerows(dock)
            bw.writerows(map(clean, rows))
    audit_configs(audits, defaults)
    passed = not any(a["errors"] for a in audits)
    dump(out/"integrity_audit.json", dict(passed=passed, defaults=defaults, runs=audits))
    table(out/"runs.csv", runs)
    summary = branch_summary(runs)
    table(out/"branch_recovery_summary.csv", summary)
    results = contrasts(runs)
    table(out/"contrasts.csv", results)
    dump(out/"stage03_analysis_dump.json", dict(
        integrity_passed=passed, runs=runs, contrasts=results, branch_recovery_summary=summary,
        methods=dict(top5pct_strict_ds="mean of lowest ceil(0.05 * n) docking scores among QED > 0.70 and SA < 3.0, where n counts all retained molecules",
                     branch_denominator="early-infeasible registered branches",
                     shallow="nonterminal cur_step <= 3", bootstrap_seed=20261224,
                     bootstrap_draws=10000, holm="first two sign-flip tests per metric",
                     missing="undefined rates null, inference requires all 25 blocks")))
    if not passed:
        raise SystemExit("Integrity checks failed. See integrity_audit.json before using results.")


if __name__ == "__main__":
    main()
