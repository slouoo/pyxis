"""Part I-2: Target-Aware Prefix Initialization (1,000 ChEMBL37 Scaffolds -> Fast Rigid QVina -> Top 12).

Pipeline:
1. Scans the ChEMBL37 BRICS pretraining views (`views_*.jsonl.gz`), extracts genuine 1-2 fragment
   BRICS prefixes (`[BOS] frag1 [SEP]` and `[BOS] frag1 [SEP] frag2 [SEP]`) with valid open
   `[PORT_n]` attachment points and drug-like core size (8..22 heavy atoms).
2. Counts canonical prefix frequencies across ChEMBL37 and caches the Top-1,000 most frequent
   unique core scaffolds (`chembl37_top1000_scaffolds.json`).
3. For each target receptor pocket, caps open `[PORT_n]` ports with hydrogen ONLY for 3D embedding
   and executes fast rigid QVina02 docking (`--exhaustiveness 1 --num_modes 1`, rigid PDBQT) across
   all 1,000 scaffolds in parallel.
4. Selects the Top-12 highest-scoring (most negative DS, deduplicated by Murcko core for structural
   diversity) scaffolds and writes a native StereoLinkGPT-compatible prefix library JSON retaining
   the exact open-port BRICS token sequences!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from pyxis.config import (
    BENCHMARK5_TARGETS,
    SERVER_CHEMBL_TRAIN_DIR,
    SERVER_VOCAB,
)

RDLogger.DisableLog("rdApp.*")


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def cap_open_ports_with_h(prefix_smiles: str) -> str | None:
    """Replace dummy port atoms `[*:n]` with H to create a neutral dockable scaffold molecule."""
    mol = Chem.MolFromSmiles(prefix_smiles)
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(1)
            atom.SetAtomMapNum(0)
            atom.SetIsotope(0)
    try:
        capped = Chem.RemoveHs(rw.GetMol())
        Chem.SanitizeMol(capped)
        if len(Chem.GetMolFrags(capped)) != 1:
            return None
        return Chem.MolToSmiles(capped, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def murcko_core(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        s = Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False) if scaf is not None else ""
        return s or Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return smiles


def _worker_scan_view_file(args: tuple[str, int, int]) -> Counter:
    path_str, min_ha, max_ha = args
    path = Path(path_str)
    counts: Counter = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("view_index", 0)) != 0:
                continue
            seq = row.get("sequence", "")
            fields = seq.split(" ")
            if len(fields) < 6 or fields[0] != "[BOS]" or fields[-1] != "[EOS]":
                continue
            # Extract 1-fragment and 2-fragment prefixes ending at [SEP]
            sep_positions = [i for i, tok in enumerate(fields) if tok == "[SEP]"]
            for cut in (1, 2):
                if len(sep_positions) <= cut:
                    continue
                pref = " ".join(fields[: sep_positions[cut - 1] + 1])
                if "[PORT_" not in pref:
                    continue
                counts[pref] += 1
    return counts


def extract_top_chembl37_scaffolds(
    chembl_train_dir: Path,
    vocab_path: Path,
    output_json: Path,
    top_n: int = 1000,
    min_heavy_atoms: int = 8,
    max_heavy_atoms: int = 22,
    max_view_files: int | None = None,
    workers: int = 32,
) -> list[dict[str, Any]]:
    """Extract Top-N frequent valid ChEMBL37 BRICS open-port prefixes ready for rigid docking."""
    if output_json.exists():
        doc = json.loads(output_json.read_text(encoding="utf-8"))
        if len(doc.get("scaffolds", [])) >= top_n:
            return doc["scaffolds"][:top_n]

    from pyxis.model import native_policy as native_mod
    from pyxis.codec import brics_codec as codec_mod
    tokenizer = native_mod.NativeTokenizer(str(vocab_path))

    view_files = sorted(chembl_train_dir.glob("views_*.jsonl.gz"))
    if max_view_files is not None:
        view_files = view_files[:max_view_files]
    if not view_files:
        raise FileNotFoundError(f"No views_*.jsonl.gz found in {chembl_train_dir}")

    total_counts: Counter = Counter()
    tasks = [(str(p), min_heavy_atoms, max_heavy_atoms) for p in view_files]
    if workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for c in ex.map(_worker_scan_view_file, tasks):
                total_counts.update(c)
    else:
        for t in tasks:
            total_counts.update(_worker_scan_view_file(t))

    scaffolds: list[dict[str, Any]] = []
    seen_canon: set[str] = set()
    seen_capped: set[str] = set()

    for sentence, freq in total_counts.most_common(top_n * 15):
        try:
            tokens = tokenizer.encode(sentence)
            if len(tokens) >= 128 or tokenizer.eos_token_id in tokens:
                continue
            mol, canon_prefix = codec_mod.partial(sentence)
            if mol is None or not canon_prefix or canon_prefix in seen_canon:
                continue
            meta = codec_mod.partial_metadata(sentence)
            if not (1 <= len(meta["open_ports"]) <= 3):
                continue
            capped = cap_open_ports_with_h(canon_prefix)
            if not capped or capped in seen_capped:
                continue
            cmol = Chem.MolFromSmiles(capped)
            if cmol is None:
                continue
            ha = cmol.GetNumHeavyAtoms()
            n_rings = cmol.GetRingInfo().NumRings()
            if not (min_heavy_atoms <= ha <= max_heavy_atoms) or n_rings < 1:
                continue
            seen_canon.add(canon_prefix)
            seen_capped.add(capped)
            scaffolds.append(
                {
                    "rank_freq": len(scaffolds),
                    "frequency": int(freq),
                    "sentence": sentence,
                    "tokens": tokens,
                    "tokens_sha256": _digest(tokens),
                    "canonical_prefix": canon_prefix,
                    "capped_smiles": capped,
                    "murcko_core": murcko_core(capped),
                    "heavy_atoms": int(ha),
                    "fragment_count": int(meta["fragment_count"]),
                    "cur_step": int(meta["fragment_count"]),
                    "open_ports": meta["open_ports"],
                    "paired_ports": meta["paired_ports"],
                }
            )
            if len(scaffolds) >= top_n:
                break
        except Exception:
            continue

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(
            {
                "source_dir": str(chembl_train_dir),
                "n_scaffolds": len(scaffolds),
                "min_heavy_atoms": min_heavy_atoms,
                "max_heavy_atoms": max_heavy_atoms,
                "scaffolds": scaffolds,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return scaffolds


def _rigid_dock_one(task: dict[str, Any]) -> dict[str, Any]:
    """Fast rigid QVina02 docking of one H-capped ChEMBL37 scaffold into a target pocket."""
    smi = task["capped_smiles"]
    receptor = task["receptor"]
    qvina = task["qvina"]
    cx, cy, cz = task["box_center"]
    sx, sy, sz = task["box_size"]

    out = dict(task)
    out["docking_affinity"] = None
    out["le_pos"] = None
    out["dock_status"] = "failed"

    with tempfile.TemporaryDirectory(prefix="taprefix_") as tmp:
        tmp_p = Path(tmp)
        mol_file = tmp_p / "lig.mol"
        pdbqt_in = tmp_p / "lig.pdbqt"
        pdbqt_out = tmp_p / "out.pdbqt"
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return out
            mol = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 0xF00D
            params.enforceChirality = True
            if AllChem.EmbedMolecule(mol, params) != 0:
                if AllChem.EmbedMolecule(mol, randomSeed=0xF00D, useRandomCoords=True, enforceChirality=True) != 0:
                    return out
            try:
                AllChem.UFFOptimizeMolecule(mol, maxIters=100)
            except Exception:
                pass
            Chem.MolToMolFile(mol, str(mol_file))

            # Standard ligand PDBQT via Open Babel pybel (keeps ROOT/ENDROOT required by QVina02);
            # collapse rotatable branches into rigid ROOT..ENDROOT (TORSDOF 0) for ultra-fast rigid scaffold pre-screening.
            from openbabel import pybel

            ob_mol = next(pybel.readfile("mol", str(mol_file)))
            raw_pdbqt = ob_mol.write("pdbqt")
            atom_lines = [ln for ln in raw_pdbqt.splitlines() if ln.startswith(("ATOM", "HETATM"))]
            if not atom_lines:
                return out
            rigid_pdbqt = "ROOT\n" + "\n".join(atom_lines) + "\nENDROOT\nTORSDOF 0\n"
            pdbqt_in.write_text(rigid_pdbqt, encoding="utf-8")

            cmd = [
                qvina,
                "--receptor", receptor,
                "--ligand", str(pdbqt_in),
                "--out", str(pdbqt_out),
                "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
                "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
                "--cpu", "1", "--exhaustiveness", "1", "--num_modes", "1", "--seed", "42",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=25)
            if proc.returncode != 0 or not pdbqt_out.exists():
                return out
            for line in pdbqt_out.read_text(encoding="utf-8").splitlines():
                if line.startswith("REMARK VINA RESULT:"):
                    aff = float(line.split()[3])
                    if math.isfinite(aff) and aff < 0:
                        out["docking_affinity"] = aff
                        out["le_pos"] = -aff / max(int(task["heavy_atoms"]), 1)
                        out["dock_status"] = "ok"
                    break
        except Exception:
            return out
    return out


def _polar_hinge_scaffolds(scaffolds):
    strict, relaxed = [], []
    for row in scaffolds:
        mol = Chem.MolFromSmiles(row["capped_smiles"])
        if mol is None or not any(a.IsInRing() and a.GetAtomicNum() in (7, 8, 16) for a in mol.GetAtoms()):
            continue
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        logp = Crippen.MolLogP(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        if tpsa >= 25 and logp <= 3.2 and hba >= 1:
            relaxed.append(row)
            if tpsa >= 35 and logp <= 2.8 and hba >= 2 and rdMolDescriptors.CalcNumHBD(mol) >= 1:
                strict.append(row)
    return strict if len(strict) >= 40 else relaxed


def build_target_aware_prefixes(
    target: str,
    scaffolds: list[dict[str, Any]],
    output_json: Path,
    receptor_file: str | None = None,
    box_center: tuple[float, float, float] | None = None,
    box_size: tuple[float, float, float] | None = None,
    top_k: int = 12,
    workers: int = 48,
    deduplicate_murcko: bool = True,
    rank_by: str = "ds",
    max_docking_affinity: float | None = None,
    polar_hinge_filter: bool = False,
) -> dict[str, Any]:
    """Rigid-dock ChEMBL37 scaffolds into `target` pocket and select Top-K as initial prefixes.

    Args:
        rank_by: "ds" (most negative raw rigid docking score) or "le" (highest rigid LE = -DS/HA).
        max_docking_affinity: optional affinity floor (e.g. -6.0) when ranking by LE to exclude tiny weak rings.
    """
    if output_json.exists():
        cached = json.loads(output_json.read_text(encoding="utf-8"))
        if cached.get("metadata", {}).get("polar_hinge_filter", False) == polar_hinge_filter:
            return cached

    if polar_hinge_filter:
        scaffolds = _polar_hinge_scaffolds(scaffolds)

    from pyxis.docking.docking_utils import DockingVina

    dv = DockingVina(target)
    rec = receptor_file or dv.receptor_file
    bc = box_center or tuple(dv.box_center)
    bs = box_size or tuple(dv.box_size)
    qvina = dv.vina_program
    try:
        Path(dv.temp_dir).rmdir()
    except OSError:
        pass

    t0 = time.time()
    tasks = [
        {**sc, "receptor": rec, "qvina": qvina, "box_center": bc, "box_size": bs}
        for sc in scaffolds
    ]
    if workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            screened = list(ex.map(_rigid_dock_one, tasks))
    else:
        screened = [_rigid_dock_one(t) for t in tasks]

    valid = [r for r in screened if r["dock_status"] == "ok" and r["docking_affinity"] is not None]
    if rank_by == "le":
        # Prefer compact, high-LE scaffolds that also clear a minimum binding affinity floor when available.
        filtered = (
            [r for r in valid if float(r["docking_affinity"]) <= float(max_docking_affinity)]
            if max_docking_affinity is not None
            else list(valid)
        )
        pool = filtered if len(filtered) >= top_k else valid
        pool.sort(key=lambda r: (-float(r["le_pos"]), float(r["docking_affinity"]), -int(r["frequency"])))
        ranked = pool
        source_tag = "target_aware_chembl37_rigid_le"
    else:
        # Rank by most negative rigid docking score (tie-break by LE then frequency)
        valid.sort(key=lambda r: (float(r["docking_affinity"]), -float(r["le_pos"]), -int(r["frequency"])))
        ranked = valid
        source_tag = "target_aware_chembl37_rigid_dock"

    chosen: list[dict[str, Any]] = []
    seen_cores: set[str] = set()
    for r in ranked:
        core = r["murcko_core"]
        if deduplicate_murcko and core in seen_cores:
            continue
        seen_cores.add(core)
        chosen.append(
            {
                "library_index": len(chosen),
                "tokens": r["tokens"],
                "tokens_sha256": r["tokens_sha256"],
                "sentence": r["sentence"],
                "canonical": r["canonical_prefix"],
                "canonical_prefix": r["canonical_prefix"],
                "capped_smiles": r["capped_smiles"],
                "murcko_core": core,
                "heavy_atoms": r["heavy_atoms"],
                "cur_step": r["cur_step"],
                "fragment_count": r["fragment_count"],
                "open_ports": r["open_ports"],
                "paired_ports": r["paired_ports"],
                "source_kind": source_tag,
                "rigid_docking_affinity": float(r["docking_affinity"]),
                "rigid_le_pos": float(r["le_pos"]),
                "chembl37_frequency": int(r["frequency"]),
                "mother": r["capped_smiles"],
                "mother_canonical": r["capped_smiles"],
                "mother_score": {"docking_affinity": float(r["docking_affinity"])},
            }
        )
        if len(chosen) >= top_k:
            break

    # Fallback without murcko dedup if fewer than top_k
    if len(chosen) < top_k:
        used_cp = {c["canonical_prefix"] for c in chosen}
        for r in ranked:
            if r["canonical_prefix"] in used_cp:
                continue
            used_cp.add(r["canonical_prefix"])
            chosen.append(
                {
                    "library_index": len(chosen),
                    "tokens": r["tokens"],
                    "tokens_sha256": r["tokens_sha256"],
                    "sentence": r["sentence"],
                    "canonical": r["canonical_prefix"],
                    "canonical_prefix": r["canonical_prefix"],
                    "capped_smiles": r["capped_smiles"],
                    "murcko_core": r["murcko_core"],
                    "heavy_atoms": r["heavy_atoms"],
                    "cur_step": r["cur_step"],
                    "fragment_count": r["fragment_count"],
                    "open_ports": r["open_ports"],
                    "paired_ports": r["paired_ports"],
                    "source_kind": source_tag,
                    "rigid_docking_affinity": float(r["docking_affinity"]),
                    "rigid_le_pos": float(r["le_pos"]),
                    "chembl37_frequency": int(r["frequency"]),
                    "mother": r["capped_smiles"],
                    "mother_canonical": r["capped_smiles"],
                    "mother_score": {"docking_affinity": float(r["docking_affinity"])},
                }
            )
            if len(chosen) >= top_k:
                break

    doc = {
        "metadata": {
            "target": target,
            "source_kind": source_tag,
            "rank_by": rank_by,
            **({"polar_hinge_filter": True} if polar_hinge_filter else {}),
            "max_docking_affinity": max_docking_affinity,
            "n_screened": len(scaffolds),
            "n_docked_ok": len(valid),
            "elapsed_seconds": round(time.time() - t0, 2),
            "top12_mean_rigid_ds": float(np.mean([c["rigid_docking_affinity"] for c in chosen])) if chosen else float("nan"),
            "top12_best_rigid_ds": float(min(c["rigid_docking_affinity"] for c in chosen)) if chosen else float("nan"),
            "top12_mean_rigid_le": float(np.mean([c["rigid_le_pos"] for c in chosen])) if chosen else float("nan"),
            "top12_mean_ha": float(np.mean([c["heavy_atoms"] for c in chosen])) if chosen else float("nan"),
        },
        "rows": chosen,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def build_hybrid_prefixes(
    ta_doc: dict[str, Any],
    v1_doc: dict[str, Any],
    output_json: Path,
    n_ta: int = 6,
    n_v1: int = 6,
    total_k: int = 12,
) -> dict[str, Any]:
    """Combine `n_ta` LE-ranked compact Target-Aware prefixes + `n_v1` own-RL training prefixes.

    Interleaves TA and own-RL entries (`[ta0, v1_0, ta1, v1_1, ...]`) so every MCTS prefix cycle
    samples both pocket-verified compact scaffolds and RL-aligned Pareto-elite cores, deduplicated
    by canonical prefix and Murcko core.
    """
    if output_json.exists():
        return json.loads(output_json.read_text(encoding="utf-8"))

    ta_rows = list(ta_doc.get("rows", []))
    v1_rows = list(v1_doc.get("rows", []))

    def _row_core(r: dict[str, Any]) -> str:
        if r.get("murcko_core"):
            return str(r["murcko_core"])
        cp = str(r.get("canonical_prefix") or r.get("canonical") or "")
        capped = cap_open_ports_with_h(cp) if cp else None
        return murcko_core(capped) if capped else cp

    seen_cp: set[str] = set()
    seen_cores: set[str] = set()
    picked_ta: list[dict[str, Any]] = []
    picked_v1: list[dict[str, Any]] = []

    for r in ta_rows:
        cp = str(r.get("canonical_prefix") or r.get("canonical") or "")
        core = _row_core(r)
        if not cp or cp in seen_cp or (core and core in seen_cores):
            continue
        seen_cp.add(cp)
        if core:
            seen_cores.add(core)
        item = dict(r)
        item["hybrid_origin"] = "target_aware_le"
        picked_ta.append(item)
        if len(picked_ta) >= n_ta:
            break

    for r in v1_rows:
        cp = str(r.get("canonical_prefix") or r.get("canonical") or "")
        core = _row_core(r)
        if not cp or cp in seen_cp or (core and core in seen_cores):
            continue
        seen_cp.add(cp)
        if core:
            seen_cores.add(core)
        item = dict(r)
        item["hybrid_origin"] = "own_rl_training"
        picked_v1.append(item)
        if len(picked_v1) >= n_v1:
            break

    # Interleave so every 4-tree cycle samples both origins
    merged: list[dict[str, Any]] = []
    for i in range(max(len(picked_ta), len(picked_v1))):
        if i < len(picked_ta):
            merged.append(picked_ta[i])
        if i < len(picked_v1):
            merged.append(picked_v1[i])

    # Top up to total_k if deduplication left fewer than total_k
    for origin, pool in (("target_aware_le", ta_rows), ("own_rl_training", v1_rows)):
        if len(merged) >= total_k:
            break
        for r in pool:
            cp = str(r.get("canonical_prefix") or r.get("canonical") or "")
            if not cp or cp in seen_cp:
                continue
            seen_cp.add(cp)
            item = dict(r)
            item["hybrid_origin"] = origin
            merged.append(item)
            if len(merged) >= total_k:
                break

    merged = merged[:total_k]
    for idx, item in enumerate(merged):
        item["library_index"] = idx

    doc = {
        "metadata": {
            "target": ta_doc.get("metadata", {}).get("target") or v1_doc.get("metadata", {}).get("target"),
            "source_kind": "hybrid_ta_le_6_plus_own_rl_6",
            "n_target_aware": sum(1 for m in merged if m.get("hybrid_origin") == "target_aware_le"),
            "n_own_rl": sum(1 for m in merged if m.get("hybrid_origin") == "own_rl_training"),
            "ta_meta": ta_doc.get("metadata", {}),
        },
        "rows": merged,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Target-Aware Prefix libraries via ChEMBL37 top-1000 rigid docking.")
    parser.add_argument("--targets", nargs="*", default=BENCHMARK5_TARGETS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chembl-train-dir", type=Path, default=SERVER_CHEMBL_TRAIN_DIR)
    parser.add_argument("--vocab", type=Path, default=SERVER_VOCAB)
    parser.add_argument("--top-n", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()

    scaffolds_json = args.output_dir / "chembl37_top1000_scaffolds.json"
    print(f"[PrefixInit] Extracting top {args.top_n} frequent ChEMBL37 BRICS scaffolds...")
    scaffolds = extract_top_chembl37_scaffolds(
        args.chembl_train_dir, args.vocab, scaffolds_json, top_n=args.top_n, workers=args.workers
    )
    print(f"[PrefixInit] Ready: {len(scaffolds)} valid BRICS scaffolds -> {scaffolds_json}")

    for target in args.targets:
        out_p = args.output_dir / f"prefixes_target_aware_{target}.json"
        doc = build_target_aware_prefixes(target, scaffolds, out_p, workers=args.workers)
        md = doc["metadata"]
        print(
            f"[PrefixInit] {target}: docked {md['n_docked_ok']}/{md['n_screened']} in {md['elapsed_seconds']}s | "
            f"Top12 best={md['top12_best_rigid_ds']:.2f}, mean={md['top12_mean_rigid_ds']:.2f}"
        )


if __name__ == "__main__":
    main()
