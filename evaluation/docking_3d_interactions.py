"""Profile model-1 docking contacts in angstroms and degrees."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

if __name__ == "__main__" and not __package__:
    import config
else:
    from pyxis import config

PHENYL = ("CG CD1 CD2 CE1 CE2 CZ",)
RINGS = {"PHE": PHENYL, "TYR": PHENYL, "HIS": ("CG ND1 CD2 CE1 NE2",),
         "TRP": ("CG CD1 NE1 CE2 CD2", "CD2 CE2 CE3 CZ2 CZ3 CH2")}
H_TYPES, CARBON = {"H", "HD", "HS"}, {"C", "A"}
POLAR = {"N", "NA", "NS", "O", "OA", "OS", "S", "SA"}
METRICS = dict(hbonds="hbond", pipi="pipi", pication="pication", halogen="halogen", hydrophobic="hydrophobic")
SCORES = ("docking_affinity", "qed", "sa_raw")
HYDROPHOBIC = set("ALA VAL LEU ILE MET PHE TRP PRO TYR".split())
CATIONS = {("ARG", "CZ"), ("ARG", "NH1"), ("ARG", "NH2"), ("LYS", "NZ")}

def _residue(a):
    return f"{a['chain']}:{a['resname']}{a['resseq']}"

def parse_pdbqt(path: Path) -> list[dict]:
    atoms, active = [], True
    with path.open(encoding="utf-8") as lines:
        for s in lines:
            record = s[:6].strip()
            if record == "MODEL":
                active = int(s[6:]) == 1
            elif active and record == "ENDMDL":
                break
            elif active and record in ("ATOM", "HETATM"):
                atom = dict(name=s[12:16].strip(), resname=s[17:20].strip(), chain=s[21].strip() or "A",
                            resseq=int(s[22:26].strip() or 0), xyz=np.array([float(s[i:i + 8]) for i in (30, 38, 46)]),
                            ad_type=s[77:79].strip() or s.split()[-1], pdb=s[:66].rstrip())
                atoms.append(dict(atom, res_id=_residue(atom), is_h=atom["ad_type"] in H_TYPES))
    return atoms

def _coords(atoms):
    return np.array([a["xyz"] for a in atoms], dtype=float).reshape(-1, 3)

def _infer_bonds(atoms):
    xyz = _coords(atoms)
    neighbors = cKDTree(xyz).query_ball_point(xyz, 1.85 + 1e-12)
    heavy = {i for i, a in enumerate(atoms) if a["ad_type"] not in H_TYPES}
    graph = [(set(js) & heavy) - {i} if i in heavy else set() for i, js in enumerate(neighbors)]
    for h in (i for i, a in enumerate(atoms) if a["ad_type"] == "HD"):
        candidates = ((math.dist(xyz[h], xyz[j]), j) for j in neighbors[h] if atoms[j]["ad_type"] in POLAR)
        d, j = min(candidates, default=(math.inf, -1))
        if round(d, 12) <= 1.25:
            graph[h].add(j)
            graph[j].add(h)
    return graph

def _find_aromatic_rings(atoms, is_receptor=False, *, bonds=None):
    def plane(label, xyz):
        center = np.mean(xyz, axis=0)
        return label, center, np.linalg.svd(xyz - center, full_matrices=False)[2][-1]
    if is_receptor:
        groups = defaultdict(dict)
        for a in atoms:
            groups[(_residue(a), a["resname"])][a["name"]] = a["xyz"]
        return [plane(label, [group[n] for n in names]) for (label, res), group in groups.items()
                for names in map(str.split, RINGS.get(res, ())) if group.keys() >= set(names)]
    graph = _infer_bonds(atoms) if bonds is None else bonds
    allowed = {i for i, a in enumerate(atoms) if a["ad_type"] in {"A", "NA", "OA", "SA", "N", "O", "S"}}
    rings, stack = [], [(i,) for i in sorted(allowed)]
    while stack:
        path = stack.pop()
        start, neighbors = path[0], graph[path[-1]] & allowed
        if len(path) >= 5 and start in neighbors and path[1] < path[-1]:  # one traversal per cycle
            rings.append(plane(len(rings), [atoms[i]["xyz"] for i in path]))
        if len(path) < 6:
            stack.extend(path + (j,) for j in sorted(neighbors) if j > start and j not in path)
    return rings

def _geometry(atoms, receptor):
    graph = _infer_bonds(atoms)
    heavy = [dict(a, serial=i + 1, res_id=_residue(a), hd=[atoms[j]["xyz"] for j in sorted(graph[i]) if atoms[j]["ad_type"] == "HD"])
             for i, a in enumerate(atoms) if a["ad_type"] not in H_TYPES]
    rings = [dict(res_id=k, xyz=p, normal=n) for k, p, n in _find_aromatic_rings(atoms, receptor, bonds=graph)]
    if receptor:
        rings.extend(a for a in heavy if (a["resname"], a["name"]) in CATIONS)
    return heavy, rings

def analyze_3d_interactions(receptor_atoms, ligand_atoms) -> dict:
    return _interactions(_geometry(receptor_atoms, True), _geometry(ligand_atoms, False))

def _pairs(left, right, cutoff):
    ds = cdist(_coords(left), _coords(right)).round(12)
    for d, i, j in sorted((ds[i, j], i, j) for i, j in zip(*np.where(ds <= cutoff))):
        r, l = left[i], right[j]
        yield r, l, d, dict(residue=r["res_id"], rec_xyz=r["xyz"].tolist(), lig_xyz=l["xyz"].tolist())

def _interactions(receptor, ligand):
    (rec, rrings), (lig, lrings) = receptor, ligand
    out, hbonds, hydrophobic = {k: [] for k in METRICS}, {}, {}
    for r, l, d, pair in _pairs(rec, lig, 4.0):
        pair.update(rec_atom=r["name"], lig_atom=l["name"])
        if r["resname"] in HYDROPHOBIC and r["ad_type"] in CARBON and l["ad_type"] in CARBON:
            hydrophobic.setdefault(r["res_id"], dict(pair, dist=d))
        if d <= 3.7 and r["ad_type"] in {"OA", "NA"} and l["ad_type"] in {"F", "Cl", "Br", "I"}:
            out["halogen"].append(dict(pair, dist=d))
        for donor, acc, direction in ((l, r, "Lig-Donor -> Rec-Acc"), (r, l, "Rec-Donor -> Lig-Acc")):
            named_acceptor = acc["name"].startswith(("O", "N")) and acc["ad_type"] not in {"C", "A", "HD"}
            if d <= 3.5 and (acc["ad_type"] in {"OA", "NA"} or named_acceptor):
                for h in donor["hd"]:
                    dh, ah = donor["xyz"] - h, acc["xyz"] - h
                    ha = round(np.linalg.norm(ah), 12)
                    angle = round(math.degrees(math.atan2(np.linalg.norm(np.cross(dh, ah)), dh @ ah)), 12)
                    if ha <= 2.8 and angle >= 120:
                        hbonds.setdefault((r["res_id"], r["name"], l["name"]), dict(pair, dist_da=d, dist_ha=ha, angle=angle,
                                          direction=direction, rec_id=r["serial"], lig_id=l["serial"]))
    out["hbonds"], out["hydrophobic"] = list(hbonds.values()), list(hydrophobic.values())
    for site, ring, d, pair in _pairs(rrings, lrings, 5.5):
        if "normal" in site:
            angle = round(math.degrees(math.acos(min(1., abs(float(site["normal"] @ ring["normal"]))))), 12)
            geometry = "Parallel" if angle <= 30 else "T-shaped" if angle >= 60 else "Offset"
            out["pipi"].append(dict(pair, dist=d, angle_deg=angle, geometry=geometry))
        else:
            out["pication"].append(dict(pair, dist=d, rec_atom=site["name"], lig_ring=ring["res_id"]))
    return out

def export_pymol_complex(receptor_path: Path, ligand_path: Path, out_pdb: Path, out_pml: Path, hbond_residues: list[str],
                         *, interactions=None):
    rec, lig = parse_pdbqt(receptor_path), parse_pdbqt(ligand_path)
    hits = analyze_3d_interactions(rec, lig) if interactions is None else interactions
    residues = set(hbond_residues) | {e["residue"] for group in hits.values() for e in group}
    protein = [f"ATOM  {i:5d}{a['pdb'][11:21]}{a['chain']}{a['pdb'][22:]}" for i, a in enumerate(rec, 1)]
    ligand = [f"HETATM{i:5d}{a['pdb'][11:17]}UNL L   1 {a['pdb'][27:]}" for i, a in enumerate(lig, len(rec) + 1)]
    out_pdb.write_text("\n".join([*protein, "TER", *ligand, "END", ""]), encoding="utf-8")
    ids = "+".join(str(i) for i, a in enumerate(rec, 1) if a["res_id"] in residues)
    pdb = out_pdb.name if out_pdb.parent == out_pml.parent else out_pdb.resolve().as_posix()
    model = "dock_" + "".join(c if c.isalnum() else "_" for c in out_pdb.stem)
    polar = model + "_polar_contacts"
    pml = ["/from pathlib import Path", f"/cmd.load(str(Path(__script__).parent / {pdb!r}), {model!r})",
           f"hide everything, {model}", f"select receptor, {model} and not hetatm", f"select ligand, {model} and hetatm",
           f"select pocket, receptor and {('id ' + ids) if ids else 'none'}", "show cartoon, receptor",
           "show sticks, pocket or ligand", "set_color crimson, [0.863, 0.078, 0.235]", "color crimson, ligand"]
    for h in hits["hbonds"]:
        pml.append(f"distance {polar}, receptor and id {h['rec_id']}, ligand and id {len(rec) + h['lig_id']}")
    if hits["hbonds"]:
        pml.extend([f"set dash_color, yellow, {polar}", f"hide labels, {polar}"])
    out_pml.write_text("\n".join([*pml, "zoom ligand, 8", ""]), encoding="utf-8")

def _scores(path):
    valid = []
    with path.open(encoding="utf-8") as lines:
        for r in (json.loads(s) for s in lines if s.strip()):
            if r.get("status", "ok") != "ok" or not r.get("smiles"):
                continue
            try:
                ds, qed, sa = (float(r[k]) for k in SCORES)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if -30 <= ds <= 50 and 0 <= qed <= 1.001 and 0 <= sa <= 10.5:
                valid.append(dict(r, docking_affinity=ds, qed=qed, sa_raw=sa))
    return sorted(valid, key=lambda r: r["docking_affinity"])

def _pose_path(row, evaluation):
    path = Path(row["scoring_artifact"]["path"].replace("\\", "/"))
    folder = path.parent if path.suffix.lower() in {".json", ".pdbqt"} else path
    for base in (evaluation / folder, folder, evaluation / "scoring_artifacts" / folder.name):
        if (base / "model1.pdbqt").is_file():
            return base / "model1.pdbqt"
    raise FileNotFoundError(f"Missing model1.pdbqt for {row['smiles']} at {path} (run {evaluation})")

def _atom_data(atoms):
    return [{k: v for k, v in a.items() if k != "pdb"} for a in atoms]

def _profile(args, target, cases, complexes):
    """Average each residue's closest interaction distance over poses contacting it."""
    evaluation = args.runs_dir / args.arm / target / f"seed{args.seed}" / "evaluation"
    rows = _scores(evaluation / "scores.jsonl")
    top = [r for r in rows if r["docking_affinity"] < config.BENCHMARK5_ACTIVE_MEDIANS[target]
           and r["qed"] > config.STRICT_QED_MIN and r["sa_raw"] < config.STRICT_SA_MAX][:50]
    by_smiles = {r["smiles"]: r for r in reversed(rows)}
    studies = [(by_smiles[c["smiles"]], f"{target}_case{i}", c.get("active_match") or {})
               for i, c in enumerate((c for c in cases if c["target"] == target), 1)]
    if top and (target != "jak2" or not studies):
        studies.append((top[0], f"{target}_top1_strict", {}))
    rec_path = args.receptor_dir / f"{target}.pdbqt"
    rec = parse_pdbqt(rec_path)
    receptor, profiles, details = _geometry(rec, True), defaultdict(list), []
    for row, case_id, match in [(r, None, {}) for r in top] + studies:
        path = _pose_path(row, evaluation)
        lig = parse_pdbqt(path)
        if not (rec and lig):
            raise ValueError(f"Missing model-1 atoms in {rec_path if not rec else path}")
        hits = _interactions(receptor, _geometry(lig, False))
        contacts = defaultdict(list)
        for kind, events in hits.items():
            for e in events:
                contacts[e["residue"]].append((kind, e.get("dist", e.get("dist_da"))))
        if case_id is None:
            for res, events in contacts.items():
                profiles[res].append(({k for k, _ in events}, min(d for _, d in events)))
        else:
            export_pymol_complex(rec_path, path, complexes / f"{case_id}.pdb", complexes / f"{case_id}.pml", list(contacts), interactions=hits)
            details.append(dict(target=target, case_id=case_id, **{k: row[k] for k in ("smiles", *SCORES)}, active_match=match,
                                matched_active_potency_nm=match.get("best_potency_nm"), **{"n_" + METRICS[k]: len(v) for k, v in hits.items()},
                                ligand_atoms=_atom_data(lig), pocket_atoms=_atom_data(a for a in rec if a["res_id"] in contacts), interactions=hits))
    hotspots = [dict(target=target, residue=res, n_poses=len(top), pct_any=100 * len(poses) / len(top),
                     **{"pct_" + v: 100 * sum(k in types for types, _ in poses) / len(top) for k, v in METRICS.items()},
                     mean_min_dist=np.mean([d for _, d in poses]))
                for res, poses in sorted(profiles.items(), key=lambda item: (-len(item[1]), item[0]))]
    return hotspots, details

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs-dir", "receptor-dir", "out-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--arm", default="part1_v23_feasible_gated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--case-studies-json", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.case_studies_json.read_text(encoding="utf-8")) if args.case_studies_json else []
    complexes = args.out_dir / "pymol_complexes"
    complexes.mkdir(parents=True, exist_ok=True)
    hotspots, details = [], []
    for target in config.BENCHMARK5_TARGETS:
        profile, studies = _profile(args, target, cases, complexes)
        hotspots.extend(profile)
        details.extend(studies)
    (args.out_dir / "docking_3d_case_interactions.json").write_text(
        json.dumps(details, indent=2, default=np.ndarray.tolist, allow_nan=False), encoding="utf-8")
    tables = [("top50_hotspots", hotspots, ["target", "residue", "n_poses", "pct_any", *("pct_" + v for v in METRICS.values()), "mean_min_dist"]),
              ("case_summary", details, ["target", "case_id", "smiles", *SCORES, "matched_active_potency_nm", *("n_" + v for v in METRICS.values())])]
    for name, rows, fields in tables:
        with (args.out_dir / f"docking_3d_{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

if __name__ == "__main__":
    main()
