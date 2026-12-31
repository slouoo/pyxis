"""Unified benchmark5-identical evaluation for matched-budget (7,096) five-model comparison."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, FilterCatalog
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from scipy.stats import wilcoxon

RDLogger.DisableLog("rdApp.*")

ROOT = Path("./results/matched_budget_7096")
RUNS_DIR = ROOT / "unified_runs"
OUT_DIR = ROOT / "eval"
RING_LIB_PATH = Path("./data/chembl_ring_systems_500000.json")
ACT_LIB_DIR = Path(
    "./results/"
    "benchmark5/exp_dynamic_12k_3seed/exact_active_scaling_eval/active_library_5targets"
)

TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
SEEDS = (42, 43, 44)
ACTIVE_MEDIANS = {
    "parp1": -10.0,
    "fa7": -8.5,
    "5ht1b": -8.7845,
    "braf": -10.3,
    "jak2": -9.1,
}
ARMS = [
    "pyxis_3k",
    "pyxis_merged_7096",
    "pyxis_no_lora_3k",
    "saturn_7096",
    "genmol_7096",
    "graph_ga_7096",
    "geam_fgib4096_3k",
    "saturn_3k",
    "genmol_3k",
    "graph_ga_3k",
    "geam_3k",
]
TRAJ_ARMS = ["saturn_7096", "genmol_7096", "graph_ga_7096"]
TRAJ_BUDGETS = [1000, 2000, 3000, 5000, 7096]

_RING_SET: set[str] = set()
_ACT_LIB: dict = {}
_CAT_PAINS = None
_CAT_BRENK = None


def _extract_ring_systems(mol: Chem.Mol) -> list[str]:
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    if not atom_rings:
        return []
    systems: list[set[int]] = []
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
    for sys_atoms in systems:
        atoms_keep = set(sys_atoms)
        for aidx in sys_atoms:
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


def _butina_count(fps: list, t_thresh: float = 0.40) -> int:
    n = len(fps)
    if n <= 1:
        return n
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend((1.0 - np.asarray(sims, dtype=float)).tolist())
    return len(Butina.ClusterData(dists, n, 1.0 - t_thresh, isDistData=True))


def _pairwise_stats(fps: list) -> tuple[float, float, int]:
    n = len(fps)
    if n < 2:
        return float("nan"), float("nan"), n
    dists = []
    sims_sum = 0.0
    ge05 = 0
    total = n * (n - 1) // 2
    for i in range(1, n):
        arr = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]), dtype=float)
        sims_sum += float(arr.sum())
        ge05 += int((arr >= 0.5).sum())
        dists.extend((1.0 - arr).tolist())
    mean_sim = sims_sum / total
    cl04 = len(Butina.ClusterData(dists, n, 0.6, isDistData=True))
    return 1.0 - mean_sim, 100.0 * ge05 / total, cl04


def _init_worker():
    global _RING_SET, _ACT_LIB, _CAT_PAINS, _CAT_BRENK
    raw_rings = json.loads(RING_LIB_PATH.read_text(encoding="utf-8"))
    if isinstance(raw_rings, dict):
        _RING_SET = set(raw_rings.get("ring_systems", raw_rings.keys()))
    else:
        _RING_SET = set(raw_rings)

    p_p = FilterCatalog.FilterCatalogParams()
    p_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    _CAT_PAINS = FilterCatalog.FilterCatalog(p_p)
    p_b = FilterCatalog.FilterCatalogParams()
    p_b.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    _CAT_BRENK = FilterCatalog.FilterCatalog(p_b)

    for t in TARGETS:
        df = pd.read_csv(ACT_LIB_DIR / f"{t}_actives.csv")
        col = "smiles_iso" if "smiles_iso" in df.columns else (
            "canonical_smiles" if "canonical_smiles" in df.columns else df.columns[0]
        )
        fps, flat_set, iso_set = [], set(), set()
        for smi in df[col].dropna().astype(str):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
            iso_set.add(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
            flat_set.add(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
        _ACT_LIB[t] = {"fps": fps, "flat_set": flat_set, "iso_set": iso_set}


def _eval_rows(arm: str, target: str, seed: int, rows: list[dict], budget_label: int) -> dict:
    cutoff = ACTIVE_MEDIANS[target]
    alib = _ACT_LIB[target]
    ds_all = []
    strict_items = []
    std_count = 0
    dock_pass = 0
    phys_strict_pass = 0
    exact_2d_all = set()
    exact_2d_strict = set()

    for idx, r in enumerate(rows):
        smi = r.get("smiles")
        ds = r.get("docking_affinity")
        if not smi or ds is None:
            continue
        ds = float(ds)
        if not (-30.0 <= ds <= 50.0):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        qed = float(r["qed"])
        sa = float(r["sa_raw"])
        ds_all.append(ds)
        flat = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if flat in alib["flat_set"]:
            exact_2d_all.add(flat)
        d_ok = ds < cutoff
        p_strict = (qed > 0.70) and (sa < 3.0)
        p_std = (qed > 0.50) and (sa < 5.0)
        if d_ok:
            dock_pass += 1
        if p_strict:
            phys_strict_pass += 1
        if d_ok and p_std:
            std_count += 1
        if d_ok and p_strict:
            if flat in alib["flat_set"]:
                exact_2d_strict.add(flat)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "__ACYCLIC__"
            strict_items.append((ds, idx, smi, mol, fp, scaf))

    strict_items.sort(key=lambda x: (x[0], x[1]))
    n_strict = len(strict_items)
    n_valid = max(len(ds_all), 1)

    k5 = max(1, int(round(0.05 * len(ds_all))))
    top5_strict_ds = float(np.mean([x[0] for x in strict_items[:k5]])) if n_strict else float("nan")
    top150_strict_ds = float(np.mean([x[0] for x in strict_items[:150]])) if n_strict else float("nan")
    top100_strict_ds = float(np.mean([x[0] for x in strict_items[:100]])) if n_strict else float("nan")

    strict_fps = [x[4] for x in strict_items]
    full_clusters = _butina_count(strict_fps, 0.40)

    top100 = strict_items[:100]
    top100_fps = [x[4] for x in top100]
    top100_scafs = len({x[5] for x in top100})
    top100_intdiv, top100_ge05, top100_clusters = _pairwise_stats(top100_fps)

    n_t100 = max(len(top100), 1)
    n_unseen, n_macro, n_alert, n_clean = 0, 0, 0, 0
    for _, _, _, mol, _, _ in top100:
        rings = _extract_ring_systems(mol)
        has_unseen = any(rs not in _RING_SET for rs in rings)
        has_macro = any(len(r) >= 8 for r in mol.GetRingInfo().AtomRings())
        has_alert = _CAT_PAINS.HasMatch(mol) or _CAT_BRENK.HasMatch(mol)
        n_unseen += int(has_unseen)
        n_macro += int(has_macro)
        n_alert += int(has_alert)
        n_clean += int((not has_unseen) and (not has_macro) and (not has_alert))

    act_fps = alib["fps"]
    is_act_neighbor = []
    max_t_strict = []
    for _, _, _, _, fp, _ in strict_items:
        sims = DataStructs.BulkTanimotoSimilarity(fp, act_fps)
        m = max(sims) if sims else 0.0
        max_t_strict.append(m)
        is_act_neighbor.append(m >= 0.50)

    def _act_clusters_topk(k):
        sub = [strict_items[i][4] for i in range(n_strict if k is None else min(k, n_strict)) if is_act_neighbor[i]]
        return _butina_count(sub, 0.40)

    return {
        "arm": arm,
        "budget_label": budget_label,
        "target": target,
        "seed": seed,
        "n_pool": len(ds_all),
        "strict_hit_pct": 100.0 * n_strict / n_valid,
        "std_hit_pct": 100.0 * std_count / n_valid,
        "dock_pass_pct": 100.0 * dock_pass / n_valid,
        "phys_strict_pct": 100.0 * phys_strict_pass / n_valid,
        "mean_ds": float(np.mean(ds_all)) if ds_all else float("nan"),
        "top5_strict_ds": top5_strict_ds,
        "top150_strict_ds": top150_strict_ds,
        "top100_strict_ds": top100_strict_ds,
        "full_clusters_t04": full_clusters,
        "top100_clusters_t04": top100_clusters,
        "top100_bm_scaffolds": top100_scafs,
        "top100_intdiv1": top100_intdiv,
        "top100_pairs_ge05_pct": top100_ge05,
        "medchem_pass_pct": 100.0 * n_clean / n_t100 if top100 else float("nan"),
        "unseen_ring_pct": 100.0 * n_unseen / n_t100 if top100 else float("nan"),
        "macro_ring_pct": 100.0 * n_macro / n_t100 if top100 else float("nan"),
        "alert_pct": 100.0 * n_alert / n_t100 if top100 else float("nan"),
        "act_clusters_full": _act_clusters_topk(None),
        "act_clusters_top50": _act_clusters_topk(50),
        "act_clusters_top100": _act_clusters_topk(100),
        "act_clusters_top200": _act_clusters_topk(200),
        "act_clusters_top500": _act_clusters_topk(500),
        "max_t_strict": max(max_t_strict) if max_t_strict else 0.0,
        "exact_2d_all_set": sorted(exact_2d_all),
        "exact_2d_strict_set": sorted(exact_2d_strict),
    }


def _worker_task(task):
    arm, target, seed, limit = task
    p = RUNS_DIR / arm / target / f"seed{seed}" / "evaluation" / "scores.jsonl"
    if not p.is_file():
        return None
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    if limit is not None:
        rows = rows[:limit]
    return _eval_rows(arm, target, seed, rows, budget_label=limit or len(rows))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(arm, t, s, None) for arm in ARMS for t in TARGETS for s in SEEDS]
    traj_tasks = [(arm, t, s, b) for arm in TRAJ_ARMS for b in TRAJ_BUDGETS for t in TARGETS for s in SEEDS]

    with ProcessPoolExecutor(max_workers=16, initializer=_init_worker) as ex:
        main_res = [r for r in ex.map(_worker_task, tasks) if r is not None]
        traj_res = [r for r in ex.map(_worker_task, traj_tasks) if r is not None]

    df_main = pd.DataFrame(main_res)
    df_traj = pd.DataFrame(traj_res)
    df_main.drop(columns=["exact_2d_all_set", "exact_2d_strict_set"]).to_csv(OUT_DIR / "matched_budget_per_pool.csv", index=False)
    df_traj.drop(columns=["exact_2d_all_set", "exact_2d_strict_set"]).to_csv(OUT_DIR / "budget_trajectory_per_pool.csv", index=False)

    mean_cols = [
        "n_pool", "strict_hit_pct", "std_hit_pct", "dock_pass_pct", "phys_strict_pct",
        "mean_ds", "top5_strict_ds", "top150_strict_ds", "top100_strict_ds",
        "full_clusters_t04", "top100_clusters_t04", "top100_bm_scaffolds",
        "top100_intdiv1", "top100_pairs_ge05_pct",
        "medchem_pass_pct", "unseen_ring_pct", "macro_ring_pct", "alert_pct", "max_t_strict",
    ]
    sum_cols = ["act_clusters_full", "act_clusters_top50", "act_clusters_top100", "act_clusters_top200", "act_clusters_top500"]

    summary_rows = []
    for arm in ARMS:
        sub = df_main[df_main["arm"] == arm]
        if sub.empty:
            continue
        rec = {"arm": arm, "n_pools": len(sub)}
        per_seed_mean = sub.groupby("seed")[mean_cols].mean()
        per_seed_sum = sub.groupby("seed")[sum_cols].sum()
        per_seed_cov = sub.groupby("seed")["act_clusters_full"].apply(lambda s: int((s > 0).sum()))
        for c in mean_cols:
            rec[f"{c}_mean"] = float(per_seed_mean[c].mean())
            rec[f"{c}_sd"] = float(per_seed_mean[c].std(ddof=1)) if len(per_seed_mean) > 1 else 0.0
        for c in sum_cols:
            rec[f"{c}_mean"] = float(per_seed_sum[c].mean())
            rec[f"{c}_sd"] = float(per_seed_sum[c].std(ddof=1)) if len(per_seed_sum) > 1 else 0.0
        rec["act_targets_cov_mean"] = float(per_seed_cov.mean())
        rec["act_top500_retention_pct"] = (
            100.0 * rec["act_clusters_top500_mean"] / rec["act_clusters_full_mean"]
            if rec["act_clusters_full_mean"] > 0 else 0.0
        )
        exact_by_t = {}
        for t in TARGETS:
            s_all = set()
            for st in sub[sub["target"] == t]["exact_2d_all_set"]:
                s_all.update(st)
            if s_all:
                exact_by_t[t] = len(s_all)
        rec["exact_2d_total"] = int(sum(exact_by_t.values()))
        rec["exact_2d_targets"] = ",".join(f"{k}:{v}" for k, v in exact_by_t.items())
        summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DIR / "matched_budget_summary_3seed.csv", index=False)

    traj_rows = []
    for arm in TRAJ_ARMS:
        for b in TRAJ_BUDGETS:
            sub = df_traj[(df_traj["arm"] == arm) & (df_traj["budget_label"] == b)]
            if sub.empty:
                continue
            rec = {"arm": arm, "budget": b}
            pm = sub.groupby("seed")[mean_cols].mean()
            ps = sub.groupby("seed")[sum_cols].sum()
            for c in ["strict_hit_pct", "top150_strict_ds", "full_clusters_t04", "top100_clusters_t04",
                      "top100_pairs_ge05_pct", "medchem_pass_pct", "unseen_ring_pct", "macro_ring_pct", "alert_pct"]:
                rec[f"{c}_mean"] = float(pm[c].mean())
                rec[f"{c}_sd"] = float(pm[c].std(ddof=1))
            for c in ["act_clusters_full", "act_clusters_top500"]:
                rec[f"{c}_mean"] = float(ps[c].mean())
                rec[f"{c}_sd"] = float(ps[c].std(ddof=1))
            traj_rows.append(rec)
    pd.DataFrame(traj_rows).to_csv(OUT_DIR / "budget_trajectory_summary.csv", index=False)

    stat_rows = []
    test_metrics = [
        "strict_hit_pct", "full_clusters_t04", "top100_clusters_t04",
        "top100_pairs_ge05_pct", "medchem_pass_pct", "act_clusters_full", "act_clusters_top500",
    ]
    for ref_arm in ["pyxis_3k", "pyxis_merged_7096"]:
        ref_df = df_main[df_main["arm"] == ref_arm].set_index(["target", "seed"])
        for cmp_arm in ["saturn_7096", "genmol_7096", "graph_ga_7096", "geam_fgib4096_3k"]:
            cmp_df = df_main[df_main["arm"] == cmp_arm].set_index(["target", "seed"])
            common = ref_df.index.intersection(cmp_df.index)
            for m in test_metrics:
                x = ref_df.loc[common, m].to_numpy(dtype=float)
                y = cmp_df.loc[common, m].to_numpy(dtype=float)
                diff = x - y
                pval = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)
                stat_rows.append({
                    "ref_arm": ref_arm, "cmp_arm": cmp_arm, "metric": m,
                    "ref_mean": float(x.mean()), "cmp_mean": float(y.mean()),
                    "mean_diff": float(diff.mean()), "wilcoxon_p": pval,
                })
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "matched_budget_wilcoxon_tests.csv", index=False)
    print("UNIFIED_EVAL_COMPLETE")
    print(df_sum[["arm", "n_pool_mean", "strict_hit_pct_mean", "top150_strict_ds_mean",
                  "full_clusters_t04_mean", "top100_clusters_t04_mean", "top100_pairs_ge05_pct_mean",
                  "medchem_pass_pct_mean", "act_clusters_full_mean", "act_clusters_top500_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
