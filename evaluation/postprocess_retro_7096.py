"""Post-process AiZynthFinder 4.4.0 retrosynthesis results for matched-budget 7,096 arms."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, FilterCatalog
from rdkit.ML.Cluster import Butina
from scipy.stats import fisher_exact

RDLogger.DisableLog("rdApp.*")

OUT = Path("./results/matched_budget_7096/retro")
RING_LIB = Path("./data/chembl_ring_systems_500000.json")


def extract_ring_systems(mol):
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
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


def main():
    raw_rings = json.loads(RING_LIB.read_text(encoding="utf-8"))
    ring_set = set(raw_rings.get("ring_systems", raw_rings.keys())) if isinstance(raw_rings, dict) else set(raw_rings)

    p_p = FilterCatalog.FilterCatalogParams()
    p_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    cat_pains = FilterCatalog.FilterCatalog(p_p)
    p_b = FilterCatalog.FilterCatalogParams()
    p_b.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    cat_brenk = FilterCatalog.FilterCatalog(p_b)

    df = pd.read_csv(OUT / "retrosynthesis_all_molecules.csv")
    unseen_list, macro_list, alert_list, clean_list = [], [], [], []
    for smi in df["canon_smiles"].astype(str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            unseen_list.append(True); macro_list.append(True); alert_list.append(True); clean_list.append(False)
            continue
        u = any(rs not in ring_set for rs in extract_ring_systems(mol))
        m = any(len(r) >= 8 for r in mol.GetRingInfo().AtomRings())
        a = cat_pains.HasMatch(mol) or cat_brenk.HasMatch(mol)
        unseen_list.append(u); macro_list.append(m); alert_list.append(a); clean_list.append((not u) and (not m) and (not a))

    df["has_unseen_ring"] = unseen_list
    df["has_macro_ring"] = macro_list
    df["has_alert"] = alert_list
    df["medchem_clean"] = clean_list
    df["clean_solved"] = df["is_solved"].astype(bool) & df["medchem_clean"].astype(bool)
    df.to_csv(OUT / "retrosynthesis_all_molecules_enriched.csv", index=False)

    sum_rows = []
    for (arm, cohort), g in df.groupby(["arm", "cohort"], sort=False):
        solved = g["is_solved"].astype(bool)
        clean_solved = g["clean_solved"].astype(bool)
        le3 = solved & (g["n_steps"].fillna(99) <= 3)
        steps = g.loc[solved, "n_steps"].dropna()
        sum_rows.append({
            "arm": arm, "cohort": cohort, "n": len(g),
            "solved_pct": 100.0 * solved.mean(),
            "clean_solved_pct": 100.0 * clean_solved.mean(),
            "le3_step_pct": 100.0 * le3.mean(),
            "mean_steps": float(steps.mean()) if len(steps) else float("nan"),
            "mean_ds": float(g["ds"].mean()),
            "unseen_ring_pct": 100.0 * g["has_unseen_ring"].mean(),
            "macro_ring_pct": 100.0 * g["has_macro_ring"].mean(),
            "alert_pct": 100.0 * g["has_alert"].mean(),
            "brics_bond_ratio": float(g["brics_bond_ratio"].mean()) if "brics_bond_ratio" in g.columns else float("nan"),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT / "matched_budget_retro_summary.csv", index=False)

    strict_df = df[df["cohort"] == "strict_top500"].copy()
    strict_df = strict_df.sort_values(["arm", "target", "ds", "canon_smiles"])
    cl_rows = []
    for arm, g_arm in strict_df.groupby("arm", sort=False):
        rec = {"arm": arm}
        for k in (10, 25, 50, 100):
            per_t, per_t_clean = [], []
            for t in ("parp1", "fa7", "5ht1b", "braf", "jak2"):
                gt = g_arm[g_arm["target"] == t].head(k).reset_index(drop=True)
                fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) for s in gt["canon_smiles"]]
                n = len(fps)
                if n == 0:
                    per_t.append(0); per_t_clean.append(0); continue
                dists = []
                for i in range(1, n):
                    dists.extend((1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]), dtype=float)).tolist())
                clusters = Butina.ClusterData(dists, n, 0.6, isDistData=True) if n > 1 else [(0,)]
                solved_arr = gt["is_solved"].astype(bool).to_numpy()
                clean_arr = gt["clean_solved"].astype(bool).to_numpy()
                per_t.append(sum(1 for c in clusters if any(solved_arr[idx] for idx in c)))
                per_t_clean.append(sum(1 for c in clusters if any(clean_arr[idx] for idx in c)))
            rec[f"top{k}_solved_clusters"] = float(np.mean(per_t))
            rec[f"top{k}_clean_solved_clusters"] = float(np.mean(per_t_clean))
        cl_rows.append(rec)
    df_cl = pd.DataFrame(cl_rows)
    df_cl.to_csv(OUT / "matched_budget_retro_solved_clusters.csv", index=False)

    f_rows = []
    for ref in ("pyxis_3k", "pyxis_merged_7096"):
        g_ref = strict_df[strict_df["arm"] == ref]
        for cmp_a in ("saturn_7096", "genmol_7096", "graph_ga_7096", "geam_fgib4096_3k"):
            g_cmp = strict_df[strict_df["arm"] == cmp_a]
            for col in ("is_solved", "clean_solved"):
                a = int(g_ref[col].sum()); b = len(g_ref) - a
                c = int(g_cmp[col].sum()); d = len(g_cmp) - c
                _, p = fisher_exact([[a, b], [c, d]])
                f_rows.append({"ref": ref, "cmp": cmp_a, "metric": col,
                               "ref_pct": 100.0 * a / len(g_ref), "cmp_pct": 100.0 * c / len(g_cmp),
                               "fisher_p": float(p)})
    pd.DataFrame(f_rows).to_csv(OUT / "matched_budget_retro_fisher_tests.csv", index=False)
    print("AIZYNTH_7096_COMPLETE")
    print(df_sum.to_string(index=False))
    print(df_cl.to_string(index=False))


if __name__ == "__main__":
    main()
