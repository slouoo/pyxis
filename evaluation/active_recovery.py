"""Measure recovery of experimentally validated actives in the five benchmark pools.

MATCHING.sqlite supplies the curated human, single-chain, native-protein references.
Only positive Ki, Kd or IC50 measurements at or below 1,000 nM qualify. Reported
upper bounds use the stated bound. Source counts overlap for shared actives.

Duplicate isomers keep the complete observation with the lowest docking score
(first on ties). Global totals sum target-specific counts. The per-target t085,
t070 and scaf columns count covered active isomers or scaffolds. Missing pools
have blank per-target values. Global mean similarity weights each target equally.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from pyxis.config import (
    BENCHMARK5_ACTIVE_MEDIANS,
    BENCHMARK5_TARGETS as _CONFIG_TARGETS,
    STANDARD_QED_MIN,
    STANDARD_SA_MAX,
    STRICT_QED_MIN,
    STRICT_SA_MAX,
)
from evaluation.evaluate_benchmark5 import _load_scores

RDLogger.DisableLog("rdApp.*")

BENCHMARK5_TARGETS = tuple(_CONFIG_TARGETS)
FLAGSHIP = "part1_v23_feasible_gated"
MODEL_LABELS = {
    FLAGSHIP: "TraceMol", "saturn": "Saturn", "genmol": "GenMol",
    "graph_ga": "Graph GA", "hiervae": "HierVAE", "geam": "GEAM", "genetic_gfn": "Genetic GFN",
    "gegl": "GEGL", "augmented_memory": "Augmented Memory", "graph_grpo": "Graph GRPO",
    "rationalerl": "RationaleRL", "reinvent": "REINVENT", "drugex": "DrugEx", "mars": "MARS",
    "ga_d": "GA+D", "freed": "FREED", "mood": "MOOD", "rxnflow": "RxnFlow", "morld": "MORLD",
}
PLAN_A_ARMS = (
    FLAGSHIP, "genmol", "graph_ga", "hiervae", "geam", "genetic_gfn",
    "augmented_memory", "graph_grpo", "rationalerl", "reinvent", "freed", "mood", "rxnflow",
)
ALL19_ARMS = tuple(MODEL_LABELS)
_REF_TABLES = (("chembl_refs", "ChEMBL37"), ("bindingdb_refs", "BindingDB202608"))
_BOTH = "ChEMBL37+BindingDB202608"
_COLUMNS = ("target", "smiles_iso", "smiles_2d", "murcko_scaffold", "source",
            "chembl_ids", "bindingdb_ids", "min_potency_nm", "endpoint")
_HIT_COLUMNS = (
    "arm", "model_label", "target", "match_type", "generated_smiles", "smiles_iso", "smiles_2d",
    "ds", "qed", "sa_raw", "is_std_hit", "is_strict_hit", "active_sources", "chembl_ids", "bindingdb_ids",
    "min_potency_nm", "endpoint",
)
_ANALOG_COLUMNS = (
    "arm", "model_label", "target", "tanimoto", "generated_smiles", "smiles_iso",
    "ds", "qed", "sa_raw", "is_std_hit", "is_strict_hit", "matched_active_smiles",
    "active_sources", "chembl_ids", "bindingdb_ids", "best_potency_nm", "best_endpoint",
)
_SCOPES = ("all", "std", "strict")
_ANALOG_THRESHOLDS = (("085", 0.85), ("070", 0.70), ("060", 0.60), ("050", 0.50))
_POOL_COLUMNS = (
    "arm", "model_label", "target", "pool_size", "n_unique_gen", "unique_generated_iso",
    *(f"exact_{kind}_{scope}" for kind in ("iso", "2d") for scope in _SCOPES),
    "exact_2d_gen_all",
    *(f"analog_{tag}_{metric}" for tag, _ in _ANALOG_THRESHOLDS
      for metric in ("gen_all", "gen_strict", "actives_covered")),
    "mean_max_tanimoto_to_actives", "max_tanimoto_to_actives",
    "scaffold_gen_all", "scaffold_gen_strict", "unique_active_scaffolds_hit",
)
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_ENDPOINTS = {"ki": "Ki", "kd": "Kd", "ic50": "IC50"}
_LABEL_KEYS = ("endpoint", "measure", "affinitytype", "measurementtype", "activitytype", "type")
_NM_FACTORS = {"m": 1e9, "mm": 1e6, "um": 1e3, "nm": 1.0, "pm": 1e-3, "fm": 1e-6}
_VALUE = re.compile(
    r"\s*(?:<=|==|[<≤=])?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*([a-zµμ]*)\s*", re.I
)
_BDBM = re.compile(r"\bBDBM[\s:_-]*(\d+)\b", re.I)


@dataclass(frozen=True)
class Molecule:
    smiles_iso: str
    smiles_2d: str
    scaffold: str
    fp: DataStructs.ExplicitBitVect


@lru_cache(maxsize=8192)
def _molecule(smiles: str) -> Molecule | None:
    mol = Chem.MolFromSmiles(smiles) if smiles.strip() else None
    if mol is None or not mol.GetNumAtoms() or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return None
    stripped = Chem.RemoveHs(mol)
    return Molecule(
        Chem.MolToSmiles(stripped, canonical=True, isomericSmiles=True),
        Chem.MolToSmiles(stripped, canonical=True, isomericSmiles=False),
        MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "",
        _MORGAN.GetFingerprint(stripped),
    )


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _first(record: dict, *keys: str) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _native_target(record: dict) -> bool:
    """The curated tables establish scope. Honor explicit target metadata when present."""
    organism = _first(record, "targetorganism", "targetspecies", "targetsourceorganism",
                      "targetsourceorganismaccordingtocuratorordatasource", "organism", "species")
    taxon = _first(record, "targettaxid", "targettaxonomyid", "taxid")
    chains = _first(record, "targetchaincount", "chaincount", "nchains", "numchains",
                    "numberofproteinchainsintarget", "numberofproteinchainsintarget1impliesamultichaincomplex")
    kind = _key(_first(record, "targettype"))
    mutation = _key(_first(record, "mutation", "targetmutation", "variantmutation", "assayvariantmutation", "variantid"))
    return (
        (not organism or re.match(r"(homo sapiens|human|9606)\b", organism, re.I) is not None)
        and taxon in ("", "9606") and chains in ("", "1", "1.0")
        and kind in ("", "singleprotein", "protein", "singlechain", "singlechainprotein", "singlechainnativeprotein")
        and mutation in ("", "0", "false", "wt", "wildtype", "native", "none", "na", "unmutated", "nomutation")
        and _key(_first(record, "ismutant", "ismutated", "mutant")) not in ("1", "true", "yes")
        and all(_key(record.get(k)) not in ("0", "false", "no") for k in ("isnative", "iswildtype", "issinglechain"))
    )


def _measurements(record: dict) -> Iterator[tuple[float, str]]:
    label = _first(record, *_LABEL_KEYS)
    standard_label = _first(record, "standardtype")
    declared = _ENDPOINTS.get(_key(standard_label or label).removesuffix("nm"))
    relation = _first(record, "relation", "qualifier")
    standard_relation = _first(record, "standardrelation")
    units = _first(record, "units", "unit")
    standard_units = _first(record, "standardunits")
    if isinstance(record.get("affinities"), list):
        # BindingDB can store several assays under one ligand, with shared units or qualifiers.
        for affinity in record["affinities"]:
            if not isinstance(affinity, dict):
                continue
            child = {_key(k): v for k, v in affinity.items()}
            if _native_target(child):
                if not _first(child, "standardtype", *_LABEL_KEYS):
                    child["endpoint"] = standard_label or label
                if not _first(child, "standardunits", "units", "unit"):
                    child["units"] = standard_units or units
                if not _first(child, "standardrelation", "relation", "qualifier"):
                    child["relation"] = standard_relation or relation
                yield from _measurements(child)

    for key, raw in record.items():
        typed = _ENDPOINTS.get(key.removesuffix("nm"))
        if typed is None and key not in ("standardvalue", "valuenm", "affinitynm", "value"):
            continue
        if key == "value":
            # A raw ChEMBL value can use different units from its standardized counterpart.
            endpoint = _ENDPOINTS.get(_key(label or standard_label).removesuffix("nm"))
            unit = units or standard_units
            bound = relation or standard_relation
        else:
            endpoint = typed or declared
            unit = "nM" if key.endswith("nm") else standard_units or units
            bound = _first(record, key.removesuffix("nm") + "relation") or standard_relation or relation
        if endpoint is None or bound not in ("", "=", "==", "<", "<=", "≤"):
            continue
        match = _VALUE.fullmatch(str(raw))
        if match:
            unit = match[2] or unit or "nM"
            factor = _NM_FACTORS.get(unit.casefold().replace("μ", "u"))
            if factor is not None:
                nm = float(match[1]) * factor
                if 0 < nm <= 1000 and math.isfinite(nm):
                    yield nm, endpoint


def _extract_evidence(evidence_json: str, source: str) -> tuple[set[str], set[str], float | None, str]:
    chembl_ids, bindingdb_ids = set(), set()
    best = (math.inf, "")
    try:
        entries = json.loads(evidence_json)
    except (TypeError, ValueError):
        return chembl_ids, bindingdb_ids, None, ""
    if isinstance(entries, dict):
        entries = entries.get("records", [entries])
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict):
            continue
        record = {_key(k): v for k, v in entry.items()}
        if not _native_target(record):
            continue
        measurement = min(_measurements(record), default=None)
        if measurement is None:
            continue
        best = min(best, measurement)
        if source == "ChEMBL37":
            if chembl_id := _first(record, "moleculechemblid"):
                chembl_ids.add(chembl_id)
        else:
            if chembl_id := _first(record, "chemblid", "moleculechemblid"):
                chembl_ids.add(chembl_id)
            monomer = _first(record, "monomerid", "bindingdbmonomerid", "bindingdbid", "bdbmid", "bdbm")
            if number := re.fullmatch(r"(\d+)(?:\.0+)?", monomer):
                bindingdb_ids.add("BDBM" + number[1])
            name = _first(record, "ligandname", "bindingdbligandname", "ligand")
            bindingdb_ids.update("BDBM" + n for n in _BDBM.findall(monomer + " " + name))
    return chembl_ids, bindingdb_ids, best[0] if math.isfinite(best[0]) else None, best[1]


def _reference_query(db: sqlite3.Connection, table: str) -> str:
    columns = {col[1].lower() for col in db.execute(f"PRAGMA table_info({table})")}

    def column(*names: str) -> str:
        for name in names:
            if name in columns:
                return name
        raise ValueError(f"{table} is missing {names[0]!r}. Found {sorted(columns)}")

    target = column("target", "target_key", "target_id", "target_slug", "target_code", "target_name")
    smiles_keys = ("identity", "smiles_iso", "isomeric_smiles", "smiles", "canonical_smiles",
                   "smiles_key", "ref_smiles")
    smiles_col = column(*smiles_keys)
    evidence_col = next((c for c in ("evidence", "evidence_json") if c in columns), "evidence")
    return f"SELECT {smiles_col}, {evidence_col} FROM {table} WHERE {target} = ? COLLATE NOCASE"


def load_and_export_active_library(
    matching_sqlite: Path, out_dir: Path,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Export one row per target/isomer and return the recovery indexes and source counts."""
    library_dir = out_dir / "active_library_5targets"
    active_db, summary = {}, []
    with closing(sqlite3.connect(matching_sqlite.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")  # Use the same read snapshot for every target and source.
        queries = {source: _reference_query(conn, table) for table, source in _REF_TABLES}
        library_dir.mkdir(parents=True, exist_ok=True)
        for target in BENCHMARK5_TARGETS:
            by_iso, by_2d, scaffolds, fps = {}, {}, set(), []
            for source, query in queries.items():
                for smiles, evidence in conn.execute(query, (target,)):
                    mol = _molecule(smiles) if isinstance(smiles, str) else None
                    if mol is None:
                        continue
                    chembl, bindingdb, potency, endpoint = _extract_evidence(evidence, source)
                    if potency is None:
                        continue
                    iso = mol.smiles_iso
                    if iso not in by_iso:
                        by_iso[iso] = dict(target=target, smiles_iso=iso, smiles_2d=mol.smiles_2d,
                                           murcko_scaffold=mol.scaffold, source=source, chembl_ids=set(),
                                           bindingdb_ids=set(), min_potency_nm=potency, endpoint=endpoint)
                        by_2d.setdefault(mol.smiles_2d, []).append(by_iso[iso])
                        if mol.scaffold:
                            scaffolds.add(mol.scaffold)
                        fps.append((iso, mol.fp))
                    record = by_iso[iso]
                    if record["source"] != source:
                        record["source"] = _BOTH
                    record["chembl_ids"].update(chembl)
                    record["bindingdb_ids"].update(bindingdb)
                    record["min_potency_nm"], record["endpoint"] = min(
                        (potency, endpoint), (record["min_potency_nm"], record["endpoint"]))

            frame = pd.DataFrame(by_iso.values(), columns=_COLUMNS).sort_values("smiles_iso")
            for col in ("chembl_ids", "bindingdb_ids"):
                frame[col] = frame[col].map(lambda ids: ";".join(sorted(ids)))
            frame.to_csv(library_dir / f"{target}_actives.csv", index=False)
            active_db[target] = dict(records_by_iso=by_iso, records_by_2d=by_2d, scaffolds=scaffolds, fps=fps)
            counts = frame["source"].value_counts()
            both = counts.get(_BOTH, 0)
            chembl_only, bindingdb_only = counts.get("ChEMBL37", 0), counts.get("BindingDB202608", 0)
            summary.append(dict(target=target, ChEMBL37=chembl_only + both, BindingDB202608=bindingdb_only + both,
                                n_actives=len(by_iso), n_unique_2d=len(by_2d), n_scaffolds=len(scaffolds),
                                n_chembl_only=chembl_only, n_bindingdb_only=bindingdb_only,
                                n_both=both, active_median=BENCHMARK5_ACTIVE_MEDIANS[target]))
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "active_library_summary.csv", index=False)
    return active_db, summary_df


@dataclass
class Generated:
    mol: Molecule
    smiles: str
    ds: float
    qed: float
    sa: float
    std: bool
    strict: bool


def _generated_pool(scores_jsonl: Path, target: str, limit: int | None = 3000) -> tuple[int, list[Generated]]:
    unique: dict[str, Generated] = {}
    med = BENCHMARK5_ACTIVE_MEDIANS[target]
    size = 0
    for row in _load_scores(scores_jsonl):
        smiles = row["smiles"]
        mol = _molecule(smiles) if isinstance(smiles, str) else None
        if mol is None:
            continue
        size += 1
        ds = float(row["docking_affinity"])
        previous = unique.get(mol.smiles_iso)
        if previous is None or ds < previous.ds:
            qed, sa = float(row["qed"]), float(row["sa_raw"])
            unique[mol.smiles_iso] = Generated(
                mol, smiles, ds, qed, sa, ds < med and qed > STANDARD_QED_MIN and sa < STANDARD_SA_MAX,
                ds < med and qed > STRICT_QED_MIN and sa < STRICT_SA_MAX,
            )
        if size == limit:
            break
    return size, list(unique.values())


class _TargetActives:
    def __init__(self, library: dict):
        self.by_iso = library["records_by_iso"]
        self.by_2d = library["records_by_2d"]
        self.scaffolds = library["scaffolds"]
        self.active_fps = [fp for _, fp in library["fps"]]
        self.active_iso_list = [iso for iso, _ in library["fps"]]


def _analog_counts(
    generated: list[Generated], actives: _TargetActives,
) -> tuple[dict, list[tuple[int, str, float]]]:
    # Reduce both axes in one pass, retaining only one similarity vector per generated isomer.
    gen_max = np.full(len(generated), np.nan)
    active_max = np.zeros(len(actives.active_fps))
    analog_hits = []
    if actives.active_fps:
        for i, g in enumerate(generated):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(g.mol.fp, actives.active_fps))
            best = sims.argmax()
            best_sim = float(sims[best])
            gen_max[i] = best_sim
            if best_sim >= 0.65:
                analog_hits.append((i, actives.active_iso_list[best], best_sim))
            np.maximum(active_max, sims, out=active_max)
    strict = np.array([g.strict for g in generated], dtype=bool)
    counts = {}
    for suffix, threshold in _ANALOG_THRESHOLDS:
        covered = gen_max >= threshold
        counts[f"analog_{suffix}_gen_all"] = int(covered.sum())
        counts[f"analog_{suffix}_gen_strict"] = int((covered & strict).sum())
        indices = np.flatnonzero(active_max >= threshold)
        counts[f"analog_{suffix}_actives_covered"] = len({actives.active_iso_list[i] for i in indices})
    counts["mean_max_tanimoto_to_actives"] = float(gen_max.mean()) if generated and actives.active_fps else None
    counts["max_tanimoto_to_actives"] = float(gen_max.max()) if generated and actives.active_fps else None
    return counts, analog_hits


def _catalog_evidence(matches: list[dict]) -> dict:
    """Combine matching isomers only for a connectivity-only catalog entry."""
    best = min(matches, key=lambda r: (r["min_potency_nm"] or math.inf, r["endpoint"]))
    sources = {r["source"] for r in matches}
    return dict(
        active_sources=best["source"] if len(sources) == 1 else _BOTH,
        chembl_ids=";".join(sorted({s for r in matches for s in r["chembl_ids"]})),
        bindingdb_ids=";".join(sorted({s for r in matches for s in r["bindingdb_ids"]})),
        min_potency_nm=best["min_potency_nm"], endpoint=best["endpoint"],
        best_potency_nm=best["min_potency_nm"], best_endpoint=best["endpoint"],
    )


def evaluate_pool(
    scores_jsonl: Path, arm: str, target: str, library: dict | _TargetActives, *, limit: int | None = 3000,
) -> tuple[dict, list[dict], list[dict]]:
    """Evaluate one pool against the active isomers of its own target."""
    actives = _TargetActives(library) if isinstance(library, dict) else library
    size, generated = _generated_pool(scores_jsonl, target, limit)
    pool = dict(arm=arm, model_label=MODEL_LABELS.get(arm, arm), target=target)
    hits = []
    for g in generated:
        mol = g.mol
        exact = actives.by_iso.get(mol.smiles_iso)
        matches = [exact] if exact is not None else actives.by_2d.get(mol.smiles_2d)
        if matches:
            hits.append(dict(**pool, match_type="exact_iso" if exact is not None else "exact_2d_only",
                             generated_smiles=g.smiles, smiles_iso=mol.smiles_iso, smiles_2d=mol.smiles_2d,
                             ds=g.ds, qed=g.qed, sa_raw=g.sa, is_std_hit=g.std, is_strict_hit=g.strict,
                             **_catalog_evidence(matches)))

    counts = dict(**pool, pool_size=size, n_unique_gen=len(generated),
                  unique_generated_iso=len(generated), exact_2d_gen_all=len(hits))
    for suffix, subset in (("all", hits), ("std", [h for h in hits if h["is_std_hit"]]),
                           ("strict", [h for h in hits if h["is_strict_hit"]])):
        counts[f"exact_iso_{suffix}"] = sum(h["match_type"] == "exact_iso" for h in subset)
        counts[f"exact_2d_{suffix}"] = len({h["smiles_2d"] for h in subset})
    analog_counts, analog_hits = _analog_counts(generated, actives)
    counts.update(analog_counts)
    analog_rows = []
    for gen_index, active_iso, similarity in analog_hits:
        g = generated[gen_index]
        active = actives.by_iso[active_iso]
        analog_rows.append(dict(
            **pool, tanimoto=similarity, generated_smiles=g.smiles, smiles_iso=g.mol.smiles_iso,
            ds=g.ds, qed=g.qed, sa_raw=g.sa, is_std_hit=g.std, is_strict_hit=g.strict,
            matched_active_smiles=active_iso, active_sources=active["source"],
            chembl_ids=";".join(sorted(active["chembl_ids"])), bindingdb_ids=";".join(sorted(active["bindingdb_ids"])),
            best_potency_nm=active["min_potency_nm"], best_endpoint=active["endpoint"],
        ))
    scaf_hits = [g for g in generated if g.mol.scaffold and g.mol.scaffold in actives.scaffolds]
    counts.update(scaffold_gen_all=len(scaf_hits), scaffold_gen_strict=sum(g.strict for g in scaf_hits),
                  unique_active_scaffolds_hit=len({g.mol.scaffold for g in scaf_hits}))
    return counts, hits, analog_rows


def _global_summary(per_target: pd.DataFrame, arms: Sequence[str]) -> pd.DataFrame:
    def targets_hit(values: pd.Series) -> int:
        return int(values.gt(0).sum())

    metrics = {"targets_evaluated": ("target", "size")}
    for kind in ("iso", "2d"):
        for scope in _SCOPES:
            column = f"exact_{kind}_{scope}"
            suffix = kind if scope == "all" else f"{kind}_{scope}"
            metrics[f"targets_hit_{suffix}"] = (column, targets_hit)
            metrics[f"total_exact_{suffix}"] = (column, "sum")
    for tag in ("085", "070"):
        column = f"analog_{tag}_gen_all"
        metrics[f"targets_hit_t{tag}"] = (column, targets_hit)
        metrics[f"total_analog_{tag}_gen"] = (column, "sum")
        metrics[f"total_analog_{tag}_actives"] = (f"analog_{tag}_actives_covered", "sum")
    for tag, _ in _ANALOG_THRESHOLDS:
        column = f"analog_{tag}_gen_all"
        metrics[f"targets_hit_g{int(tag)}"] = (column, targets_hit)
        metrics[f"total_gen_{tag}"] = (column, "sum")
        if tag in ("060", "050"):
            strict = f"analog_{tag}_gen_strict"
            metrics[f"targets_hit_g{int(tag)}_strict"] = (strict, targets_hit)
            metrics[f"total_gen_{tag}_strict"] = (strict, "sum")
    metrics.update(total_scaffold_gen=("scaffold_gen_all", "sum"),
                   total_unique_active_scaffolds=("unique_active_scaffolds_hit", "sum"),
                   targets_hit_scaf_strict=("scaffold_gen_strict", targets_hit),
                   total_scaf_strict=("scaffold_gen_strict", "sum"),
                   mean_max_tanimoto=("mean_max_tanimoto_to_actives", "mean"),
                   peak_max_tanimoto=("max_tanimoto_to_actives", "max"))

    summary = per_target.groupby("arm").agg(**metrics).reindex(pd.Index(arms, name="arm"))
    summary["targets_evaluated"] = summary["targets_evaluated"].fillna(0).astype(int)
    summary.insert(0, "model_label", [MODEL_LABELS.get(arm, arm) for arm in arms])
    detail = {"iso": "exact_iso_all", "2d": "exact_2d_all", "t085": "analog_085_actives_covered",
              "t070": "analog_070_actives_covered", "scaf": "unique_active_scaffolds_hit",
              "g60": "analog_060_gen_all", "g50": "analog_050_gen_all",
              "g50_strict": "analog_050_gen_strict", "scaf_strict": "scaffold_gen_strict"}
    for target in BENCHMARK5_TARGETS:
        group = per_target.loc[per_target["target"] == target].set_index("arm")
        for suffix, column in detail.items():
            summary[f"{target}_{suffix}"] = group[column].astype("Int64")
    return summary.reset_index().convert_dtypes()


_worker_libraries: dict[str, _TargetActives] = {}


def _init_worker(libraries: dict[str, _TargetActives]) -> None:
    global _worker_libraries
    _worker_libraries = libraries


def _worker_pool(task: tuple[str, str, Path, int | None]) -> tuple[dict, list[dict], list[dict]]:
    arm, target, path, limit = task
    return evaluate_pool(path, arm, target, _worker_libraries[target], limit=limit)


def _recovery_tables(
    matching_sqlite: Path, runs_dir: Path, out_dir: Path, seed: int, arms: Sequence[str],
    *, workers: int = 1, limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if workers < 1:
        raise ValueError("workers must be positive")
    arms = tuple(dict.fromkeys(arms))
    active_db, lib_summary = load_and_export_active_library(matching_sqlite, out_dir)
    libraries = {target: _TargetActives(active_db[target]) for target in BENCHMARK5_TARGETS}
    tasks = []
    for target in BENCHMARK5_TARGETS:
        for arm in arms:
            path = runs_dir / arm / target / f"seed{seed}" / "evaluation" / "scores.jsonl"
            if path.is_file():
                tasks.append((arm, target, path, limit))

    if workers == 1 or len(tasks) < 2:
        results = [evaluate_pool(path, arm, target, libraries[target], limit=limit)
                   for arm, target, path, limit in tasks]
    else:
        with ProcessPoolExecutor(min(workers, len(tasks)), initializer=_init_worker, initargs=(libraries,)) as pool:
            results = list(pool.map(_worker_pool, tasks))
    per_target = pd.DataFrame([counts for counts, _, _ in results], columns=_POOL_COLUMNS)
    per_target.insert(3, "seed", seed)
    exact_hits_rows = [hit for _, hits, _ in results for hit in hits]
    hits = pd.DataFrame(exact_hits_rows, columns=_HIT_COLUMNS)
    analogs = pd.DataFrame([row for _, _, rows in results for row in rows], columns=_ANALOG_COLUMNS)
    return per_target, _global_summary(per_target, arms), hits, analogs, lib_summary


def _export_recovery(
    out_dir: Path, per_target: pd.DataFrame, summary: pd.DataFrame, hits: pd.DataFrame, analogs: pd.DataFrame,
) -> None:
    per_target.to_csv(out_dir / "active_recovery_per_target.csv", index=False)
    summary.to_csv(out_dir / "active_recovery_global_all19.csv", index=False)
    plan_a = summary[summary["arm"].isin(PLAN_A_ARMS)]
    plan_a.to_csv(out_dir / "active_recovery_global_planA_1v12.csv", index=False)
    hits.to_csv(out_dir / "exact_active_hits_catalog.csv", index=False)
    analogs.sort_values("tanimoto", ascending=False, kind="stable").to_csv(
        out_dir / "top_active_analogs_catalog.csv", index=False)


def evaluate_active_recovery(
    matching_sqlite: Path, runs_dir: Path, out_dir: Path, seed: int = 42, arms: tuple[str, ...] = ALL19_ARMS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Export and return per-target metrics, model totals and the exact-hit catalog for all scored rows."""
    per_target, summary, hits, analogs, _ = _recovery_tables(matching_sqlite, runs_dir, out_dir, seed, arms)
    _export_recovery(out_dir, per_target, summary, hits, analogs)
    return per_target, summary, hits


def _print_summary(lib_summary: pd.DataFrame, summary: pd.DataFrame, seed: int) -> None:
    shown = {"target": "Target", "ChEMBL37": "ChEMBL37", "BindingDB202608": "BindingDB202608",
             "n_actives": "Unique iso", "n_unique_2d": "Unique 2D", "n_scaffolds": "Scaffolds"}
    print("Experimental active library\n" + lib_summary[list(shown)].rename(columns=shown).to_string(index=False))
    display = {"model_label": "Model", "targets_evaluated": "Pools", "targets_hit_iso": "Targets (iso)",
               "total_exact_iso": "Actives (iso)", "targets_hit_2d": "Targets (2D)", "total_exact_2d": "Actives (2D)",
               "total_exact_2d_std": "2D std", "total_exact_2d_strict": "2D strict",
               "total_analog_085_actives": "Actives T>=0.85", "total_analog_070_actives": "Actives T>=0.70"}
    print(f"\nActive recovery (seed {seed})\n" + summary[list(display)].rename(columns=display).to_string(index=False))


def run_active_recovery(
    matching_sqlite: Path, runs_dir: Path, out_dir: Path, arms: Sequence[str] | None = ALL19_ARMS,
    seed: int = 42, workers: int = 1,
) -> None:
    """Export the original benchmark pools capped at 3,000 valid rows per arm and target."""
    if not runs_dir.is_dir():
        raise NotADirectoryError(runs_dir)
    if arms is None:
        arms = sorted(d.name for d in runs_dir.iterdir() if d.is_dir())
    per_target, summary, hits, analogs, lib_summary = _recovery_tables(
        matching_sqlite, runs_dir, out_dir, seed, arms, workers=workers, limit=3000,
    )
    if per_target.empty:
        raise ValueError(f"No benchmark score pools for the selected arms and seed {seed} under {runs_dir}")
    for tag in ("085", "070"):
        summary[f"total_analog_{tag}"] = summary[f"total_analog_{tag}_actives"]
    hits = hits.assign(best_potency_nm=hits["min_potency_nm"], best_endpoint=hits["endpoint"])
    _export_recovery(out_dir, per_target, summary, hits, analogs)
    _print_summary(lib_summary, summary, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the benchmark active library and evaluate model recovery.")
    parser.add_argument("--matching-sqlite", type=Path, default=Path("MATCHING.sqlite"))
    parser.add_argument("--runs-dir", type=Path, required=True, help="Directory containing arm/target/seedN pools.")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path, help="Write recovery tables for all valid scored molecules.")
    output.add_argument("--out-dir", type=Path, help="Write the original 3,000-row benchmark tables.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--arms", nargs="+", help="Space-separated arm names.")
    group.add_argument("--all-arms", action="store_true", help="Evaluate all 19 benchmark arms (default: Plan A).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1, help="Parallel pools (default: one process).")
    args = parser.parse_args()
    if args.out_dir is not None:
        arms = None if args.all_arms else args.arms or ALL19_ARMS
        run_active_recovery(args.matching_sqlite, args.runs_dir, args.out_dir, arms, args.seed, args.workers)
        return
    arms = args.arms or (ALL19_ARMS if args.all_arms else PLAN_A_ARMS)
    per_target, summary, hits, analogs, lib_summary = _recovery_tables(
        args.matching_sqlite, args.runs_dir, args.output_dir, args.seed, arms, workers=args.workers,
    )
    _export_recovery(args.output_dir, per_target, summary, hits, analogs)
    _print_summary(lib_summary, summary, args.seed)


if __name__ == "__main__":
    main()
