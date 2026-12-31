"""Render Pyxis-style receptor and pocket views with projected annotation coordinates."""
import argparse, json, math, sys
from collections import deque
from tempfile import TemporaryDirectory
from itertools import product
from operator import itemgetter
from pathlib import Path
import numpy as np
from PIL import Image

if __package__:
    from .palettes import PALETTE_NAMES, get_palette, hex_to_rgb01
else:
    from palettes import PALETTE_NAMES, get_palette, hex_to_rgb01

def build_palette(palette_name):
    pal = get_palette(palette_name)
    picat = pal["HERO_LIGHT"] if palette_name in ("S1_B1_coral_cobalt", "S2_rose_steel") else pal["WARN_DARK"]
    contacts = {
        "hbonds": (4, "pyxis_hb", pal["POSITIVE"]),
        "pipi": (3, "pyxis_pipi", pal["PRIMARY"]),
        "halogen": (2, "pyxis_hal", pal["WARN"]),
        "pication": (1, "pyxis_picat", picat),
    }
    palette = {
        "pyxis_rose": hex_to_rgb01(pal["HERO"]),
        "pyxis_rose_o": hex_to_rgb01(pal["PYMOL_O"]),
        "pyxis_cobalt": hex_to_rgb01(pal["PYMOL_N"]),
        "pyxis_s": hex_to_rgb01(pal["PYMOL_S"]),
        "pyxis_hal_atom": hex_to_rgb01(pal["PYMOL_HAL"]),
        "pyxis_pocket_c": [0.58, 0.64, 0.70],
        "pyxis_cart": [0.84, 0.87, 0.90],
        "pyxis_surf": [0.84, 0.88, 0.91],
        "pyxis_outline": hex_to_rgb01(pal["INK"]),
    }
    for _, name, color_hex in contacts.values():
        palette[name] = hex_to_rgb01(color_hex)
    return palette, contacts

PALETTE, CONTACTS = build_palette("S1_B1_coral_cobalt")

def project_uv(xyz, view, fov_deg, width, height):
    v = np.asarray(view, dtype=float)
    R = v[:9].reshape(3, 3).T
    shift = v[9:12]
    origin = v[12:15]
    cam = R @ (np.asarray(xyz, dtype=float) - origin) + shift
    half_h = abs(shift[2]) * math.tan(math.radians(fov_deg / 2.0))
    half_w = half_h * (width / height)
    return float(0.5 + cam[0] / (2.0 * half_w)), float(0.5 + cam[1] / (2.0 * half_h))

def pml(commands):
    cmd.do(commands, flush=1)

def sticks(sel, radius, carbon):
    pml(f"show sticks, {sel}; set stick_radius, {radius}, {sel}")
    colors = {"C": carbon, "N": "pyxis_cobalt", "O": "pyxis_rose_o", "S": "pyxis_s",
              "F+Cl+Br+I": "pyxis_hal_atom"}
    for elem, color in colors.items():
        cmd.color(color, f"{sel} and elem {elem}")

def contact(row):
    if isinstance(row, str):
        return math.inf, row, {}
    raw = row.get("residue") or row.get("res") or row.get("rec_res") or row.get("rec_residue") or row["raw"]
    return float(row["dist_da"] if row.get("dist_da") is not None else row.get("dist", math.inf)), raw, row

def pocket(data, target):
    groups = {k: sorted(map(contact, data.get(k, [])), key=itemgetter(0)) for k in (*CONTACTS, "hydrophobic")}
    hydro = groups.pop("hydrophobic")
    first = [rows[0] for rows in groups.values() if rows]
    rest = sorted((r for rows in groups.values() for r in rows[1:]), key=itemgetter(0))
    directional = first + rest
    all_rows = directional + hydro
    candidates = directional
    chosen = list(dict.fromkeys(raw for _, raw, _ in candidates))[:6]
    residues = []
    priority = {"hbonds": 0, "halogen": 1, "pipi": 2, "pication": 3}
    lig_xyz = cmd.get_coords("lig and not hydro", 1)
    if lig_xyz is None or not len(lig_xyz):
        raise ValueError(f"{target} has no ligand heavy atoms")
    cmd.select("pocket_sel", "none")
    for raw in chosen:
        matches = [r for r in all_rows if r[1] == raw and "rec_xyz" in r[2]]
        if not matches:
            continue
        first_row = min(matches, key=itemgetter(0))[2]
        ref_xyz = np.asarray(first_row["rec_xyz"], dtype=float)
        ch, code = raw.split(":")
        sel = f'rec and chain "{ch}" and resn {code[:3]} and resi {code[3:]}'
        atoms = []
        cmd.iterate_state(1, sel, "out.append((ID, (x, y, z)))", space=dict(out=atoms))
        if not atoms:
            continue
        atom_xyz = np.asarray([pos for _, pos in atoms], dtype=float)
        seed = np.argmin(np.linalg.norm(atom_xyz - ref_xyz, axis=1))
        comp_ids = {atoms[seed][0]}
        queue = deque([seed])
        while queue:
            current = queue.popleft()
            distances = np.linalg.norm(atom_xyz - atom_xyz[current], axis=1)
            for i in np.flatnonzero(distances <= 1.95):
                atom_id = atoms[i][0]
                if atom_id not in comp_ids:
                    comp_ids.add(atom_id)
                    queue.append(i)
        comp_sel = f"id {'+'.join(map(str, sorted(comp_ids)))}"
        dir_matches = [(d, k, r) for k, rows in groups.items()
                       for d, residue, r in rows if residue == raw]
        dir_kinds = {k for _, k, _ in dir_matches}
        rec_atoms = {str(r.get("rec_atom", "")).upper() for _, _, r in dir_matches}
        uses_bb = (code[:3].upper() == "GLY") or bool(rec_atoms & {"N", "O", "C", "CA"})
        uses_sc = any(k in ("pipi", "pication") for k in dir_kinds) or bool(
            rec_atoms - {"N", "O", "C", "CA", "", "RING"}
        )
        if uses_sc and not uses_bb:
            disp_sel = f"({comp_sel}) and (sidechain or name CA)"
        elif uses_bb and not uses_sc:
            disp_sel = f"({comp_sel}) and name N+CA+C+O+CB"
        else:
            disp_sel = f"({comp_sel})"
        cmd.select("pocket_sel", disp_sel, merge=1)
        disp_xyz = cmd.get_coords(f"({disp_sel}) and not hydro", 1)
        if disp_xyz is None or not len(disp_xyz):
            continue
        d, primary_kind, primary_row = min(dir_matches, key=lambda row: (priority[row[1]], row[0]))
        anchor_xyz = np.asarray(primary_row["rec_xyz"], dtype=float)
        residues.append(dict(
            label=raw, xyz=disp_xyz.mean(axis=0), anchor_xyz=anchor_xyz,
            primary_kind=primary_kind, primary_dist=round(d, 2),
            dist_text=f"{d:.2f} Å", color_hex=CONTACTS[primary_kind][2],
        ))
    return residues, {k: [r for r in rows if r[1] in chosen][:CONTACTS[k][0]] for k, rows in groups.items()}

def keep_interacting_hydrogens(hbonds):
    h_atoms = []
    cmd.iterate_state(1, "(lig or pocket_sel) and elem H", "out.append((ID, (x, y, z)))",
                      space=dict(out=h_atoms))
    keep_ids = set()
    min_cos = math.cos(math.radians(65.0))
    for _, _, row in hbonds:
        p_lig = np.asarray(row["lig_xyz"], float)
        p_rec = np.asarray(row["rec_xyz"], float)
        bond = p_rec - p_lig
        length = np.linalg.norm(bond)
        if length == 0:
            continue
        toward_rec = bond / length
        for donor, direction in ((p_lig, toward_rec), (p_rec, -toward_rec)):
            for atom_id, h_xyz in h_atoms:
                offset = np.asarray(h_xyz) - donor
                distance = np.linalg.norm(offset)
                if 0 < distance <= 1.25 and offset @ direction >= distance * min_cos:
                    keep_ids.add(atom_id)
    if keep_ids:
        cmd.remove(f"elem H and not id {'+'.join(map(str, sorted(keep_ids)))}")
        cmd.color("white", "elem H")
    else:
        cmd.remove("elem H")

def draw_contacts(groups):
    polar, rings, dist_obj_names = [], [], []
    for kind, rows in groups.items():
        _, cname, color_hex = CONTACTS[kind]
        for i, (d, _, row) in enumerate(rows):
            name, p1, p2 = f"{kind}_{i}", f"{kind}_{i}_p1", f"{kind}_{i}_p2"
            ends = [row["lig_xyz"], row["rec_xyz"]]
            for atom, xyz in zip((p1, p2), ends):
                cmd.pseudoatom(atom, pos=xyz)
                cmd.hide("everything", atom)
            cmd.distance(name, p1, p2)
            dist_obj_names.append(name)
            cmd.color(cname, name)
            pml(f"set dash_radius, 0.052, {name}; set dash_length, 0.22, {name}; "
                f"set dash_gap, 0.18, {name}; set dash_round_ends, 0, {name}; hide labels, {name}")
            labels = polar if kind in ("hbonds", "halogen") else rings
            labels.append((d, dict(text=f"{d:.2f} Å", kind=kind, color_hex=color_hex, xyz=np.mean(ends, axis=0))))
    best = sorted(polar, key=itemgetter(0)) + sorted(rings, key=itemgetter(0))[:2]
    distances = [label for _, label in best[:4]]
    return distances, dist_obj_names

def orient_surface_to_pocket():
    rec_xyz = cmd.get_coords("rec and not hydro", 1)
    lig_xyz = cmd.get_coords("lig and not hydro", 1)
    if rec_xyz is None or lig_xyz is None:
        raise ValueError("Surface orientation requires receptor and ligand heavy atoms")
    rec_c = rec_xyz.mean(axis=0, dtype=float)
    lig_c = lig_xyz.mean(axis=0, dtype=float)
    offsets = rec_xyz - lig_c
    outward = lig_c - rec_c

    directions = np.array([ijk for ijk in product((-1, 0, 1), repeat=3) if any(ijk)], dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def blocking_score(d):
        proj = offsets @ d
        perp = np.linalg.norm(offsets - np.outer(proj, d), axis=1)
        return np.count_nonzero((proj > 1.2) & (perp < 5.0)), -(outward @ d)

    d_best = min(directions, key=blocking_score)
    up = (0, 1, 0) if abs(d_best[1]) < 0.99 else (0, 0, 1)
    right = np.cross(up, d_best)
    right /= np.linalg.norm(right)
    up = np.cross(d_best, right)

    basis = np.column_stack((right, up, d_best))
    lig_proj = lig_xyz @ basis
    lig_span = np.ptp(lig_proj, axis=0)
    mid_x, mid_y = lig_proj[:, :2].min(axis=0) + 0.5 * lig_span[:2]
    mid_z = lig_proj[:, 2].mean()
    origin = basis @ np.array([mid_x, mid_y, mid_z])
    half_extent = 0.5 * max(lig_span[0], lig_span[1]) + 4.8
    fov_deg = cmd.get_setting_float("field_of_view")
    z_dist = half_extent / math.tan(math.radians(fov_deg / 2.0))

    view = list(cmd.get_view())
    # PyMOL stores the world-to-camera rotation in column-major order.
    view[:9] = basis.ravel().tolist()
    view[9:12] = [0.0, 0.0, -z_dist]
    view[12:15] = origin.tolist()
    rec_z = (rec_xyz - origin) @ d_best
    view[15] = max(1.0, z_dist - float(rec_z.max()) - 4.0)
    view[16] = z_dist - float(rec_z.min()) + 6.0
    cmd.set_view(view)

def orient_pocket_clear_ligand(residues, groups):
    """Search the full sphere for a clear orthoscopic view of sticks and contacts."""
    lig_xyz = cmd.get_coords("lig and not hydro", 1)
    res_xyz = cmd.get_coords("pocket_sel and not hydro", 1)
    if lig_xyz is None or not len(lig_xyz):
        raise ValueError("Pocket orientation requires ligand heavy atoms")
    if res_xyz is None:
        res_xyz = np.empty((0, 3))

    lig_center = lig_xyz.mean(axis=0, dtype=float)
    lig_offsets = lig_xyz - lig_center
    eigvals, eigvecs = np.linalg.eigh(lig_offsets.T @ lig_offsets / max(len(lig_xyz) - 1, 1))
    eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]
    v3 = eigvecs[:, 2]
    planarity = 1.0 - eigvals[2] / max(eigvals[1], 1e-6)
    li, lj = np.triu_indices(len(lig_xyz), k=1)
    distant = np.linalg.norm(lig_offsets[li] - lig_offsets[lj], axis=1) > 2.15
    li, lj = li[distant], lj[distant]
    atom_deltas = res_xyz[:, None, :] - lig_xyz
    offsets = np.vstack((lig_xyz, res_xyz)) - lig_center
    anchors = np.asarray([r["anchor_xyz"] for r in residues], dtype=float).reshape(-1, 3)
    rows = [row for contacts in groups.values() for _, _, row in contacts]
    dash_p1 = np.asarray([r["lig_xyz"] for r in rows], dtype=float).reshape(-1, 3)
    dash_p2 = np.asarray([r["rec_xyz"] for r in rows], dtype=float).reshape(-1, 3)
    ai, aj = np.triu_indices(len(anchors), k=1)
    i, j = np.triu_indices(len(rows), k=1)

    def orient(a, b, c):
        ab, ac = b - a, c - a
        return ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]

    def crossings(start, end):
        a, b, c, d = start[i], end[i], start[j], end[j]
        separate = np.logical_and.reduce([
            np.sum((p - q) ** 2, axis=1) > 0.35 ** 2
            for p in (a, b) for q in (c, d)
        ])
        # Bounding boxes also exclude disjoint collinear segments.
        boxes_overlap = np.all(
            np.maximum(np.minimum(a, b), np.minimum(c, d))
            <= np.minimum(np.maximum(a, b), np.maximum(c, d)), axis=1
        )
        return np.count_nonzero(
            separate & boxes_overlap
            & (orient(a, b, c) * orient(a, b, d) <= 0)
            & (orient(c, d, a) * orient(c, d, b) <= 0)
        )

    def score(rotation):
        plane = rotation[:, :2]
        lig_2d = lig_offsets @ plane
        cov = lig_2d.T @ lig_2d / max(len(lig_2d) - 1, 1)
        s1, s2 = np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[::-1], 0))
        lig_self_ov = np.count_nonzero(np.linalg.norm(lig_2d[li] - lig_2d[lj], axis=1) < 0.95)
        face_align = abs(float(rotation[:, 2] @ v3))
        proj = atom_deltas @ rotation
        xy_sq = np.sum(proj[..., :2] ** 2, axis=-1)
        front = np.count_nonzero((proj[..., 2] > 0.25) & (xy_sq < 2.2 ** 2))
        overlap = np.count_nonzero(xy_sq < 1.50 ** 2)

        points = anchors @ plane
        d_anc = np.linalg.norm(points[ai] - points[aj], axis=1)
        start, end = dash_p1 @ plane, dash_p2 @ plane
        lengths = np.linalg.norm(end - start, axis=1)
        n_cross = crossings(start, end)
        xy = offsets @ plane
        inset = np.count_nonzero(np.all(xy < -0.25 * np.ptp(xy, axis=0), axis=1))
        total = (
            160.0 * front + 14.0 * overlap + 38.0 * lig_self_ov
            - 22.0 * s1 * s2 - 34.0 * s2 - 28.0 * planarity * face_align
            + 60.0 * n_cross + 24.0 * np.sum(np.maximum(0.0, 2.8 - d_anc) ** 2)
            + 40.0 * np.count_nonzero(d_anc < 1.9)
            + 28.0 * np.sum(np.maximum(0.0, 1.5 - lengths) ** 2) + 2.5 * inset
        )
        return total, s2, lig_self_ov, front, n_cross, d_anc.min() if d_anc.size else math.nan

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    best = None
    for index in range(220):
        z = 1.0 - 2.0 * (index + 0.5) / 220
        radius = math.sqrt(1.0 - z * z)
        phi = index * golden_angle
        d = np.array([radius * math.cos(phi), radius * math.sin(phi), z])

        # PCA in an orthonormal basis of the viewing plane.
        x = np.array([-math.sin(phi), math.cos(phi), 0.0])
        basis = np.column_stack((x, np.cross(d, x)))
        projected = lig_offsets @ basis
        _, axes = np.linalg.eigh(projected.T @ projected)
        right = basis @ axes[:, -1]
        for horizontal in (right, -right):
            rotation = np.column_stack((horizontal, np.cross(d, horizontal), d))
            metrics = score(rotation)
            if best is None or metrics[0] < best[0]:
                best = metrics
                best_rotation = rotation

    view = list(cmd.get_view())
    view[:9] = best_rotation.ravel().tolist()
    view[12:15] = lig_center.tolist()
    cmd.set_view(view)
    cmd.zoom("lig or pocket_sel", 3.85)
    view = list(cmd.get_view())
    view[9:11] = [0.0, 0.0]
    view[12:15] = lig_center.tolist()
    cmd.set_view(view)
    return best

def render(case, pdb_dir, out_dir):
    target = case["target"].lower()
    pdb = pdb_dir / f"{case['case_id']}.pdb"
    if not pdb.is_file():
        pdb = pdb_dir / f"{target}_top1_3seed.pdb"
    cmd.reinitialize()
    for name, rgb in PALETTE.items():
        cmd.set_color(name, rgb)
    cmd.load(str(pdb), "pose")
    if cmd.count_atoms("all") <= 0:
        raise ValueError(f"No atoms loaded from {pdb}")
    pml("bg_color white; set ray_opaque_background, 1; set orthoscopic, 1; set antialias, 2; set depth_cue, 0")
    pml("set stick_h_scale, 0.75; set valence, 0; set stick_ball, 0; set surface_quality, 1")
    pml("select rec, not hetatm; select lig, hetatm; hide everything")
    residues, groups = pocket(case["interactions"], target)
    keep_interacting_hydrogens(groups.get("hbonds", []))
    cmd.viewport(900, 900)
    pml("show surface, rec; color pyxis_surf, rec and not elem H; set transparency, 0.36, rec; set transparency_mode, 2")
    pml("set two_sided_lighting, 1; set ray_interior_color, pyxis_surf;")
    pml("set ray_trace_mode, 0; set ray_shadows, 0; set ambient, 0.48; set direct, 0.52; set specular, 0.18")
    sticks("lig", 0.30, "pyxis_rose")
    orient_surface_to_pocket()
    cmd.ray(900, 900)
    cmd.png(str(out_dir / f"{target}_surface.png"), dpi=300)

    cmd.viewport(1890, 1440)
    cmd.hide("surface", "rec")
    cmd.unset("ray_interior_color")
    sticks("lig", 0.25, "pyxis_rose")
    sticks("pocket_sel", 0.19, "pyxis_pocket_c")
    distances, dist_obj_names = draw_contacts(groups)
    best_score, lig_s2, lig_self_ov, front, n_cross, min_anchor = orient_pocket_clear_ligand(residues, groups)
    print(f"{target} best_score={best_score:.2f} lig_s2={lig_s2:.2f} lig_self_ov={lig_self_ov} "
          f"front={front} n_cross={n_cross} min_anchor={min_anchor:.2f}", flush=True)
    camera = cmd.get_view(), cmd.get_setting_float("field_of_view"), 1890, 1440
    for label in residues + distances:
        label["u"], label["v"] = project_uv(label.pop("xyz"), *camera)
    for residue in residues:
        residue["anchor_u"], residue["anchor_v"] = project_uv(residue.pop("anchor_xyz"), *camera)
    stick_xyz = cmd.get_coords("(lig or pocket_sel) and not hydro", 1)
    stick_uv = [project_uv(xyz, *camera) for xyz in stick_xyz]
    lig_xyz = cmd.get_coords("lig and not hydro", 1)
    meta = json.dumps(dict(
        residues=residues, distances=distances, stick_uv=stick_uv,
        lig_center_uv=project_uv(lig_xyz.mean(axis=0), *camera),
        lig_uv=[project_uv(xyz, *camera) for xyz in lig_xyz],
    ), ensure_ascii=False, indent=2)
    (out_dir / f"{target}_pocket_meta.json").write_text(meta + "\n", encoding="utf-8")

    with TemporaryDirectory(dir=out_dir) as tmp:
        tmp_bg = str(Path(tmp) / "cartoon.png")
        tmp_fg = str(Path(tmp) / "sticks.png")

        # Keep the camera fixed across both layers.
        cmd.hide("everything", "lig or pocket_sel")
        for name in dist_obj_names:
            cmd.hide("everything", name)
        cmd.show("cartoon", "rec")
        pml("set cartoon_color, pyxis_cart; set cartoon_transparency, 0.82; "
            "set cartoon_smooth_loops, 1; set cartoon_flat_sheets, 1; "
            "set cartoon_fancy_helices, 0; set transparency_mode, 2")
        pml("set ray_opaque_background, 1; set ray_trace_mode, 0; set ray_shadows, 0; "
            "set ambient, 0.58; set direct, 0.42; set specular, 0.08")
        cmd.ray(1890, 1440)
        cmd.png(tmp_bg, dpi=300)

        cmd.hide("cartoon", "rec")
        cmd.show("sticks", "lig or pocket_sel")
        for name in dist_obj_names:
            cmd.show("dashes", name)
        pml("set ray_opaque_background, 0; set ray_trace_mode, 1; "
            "set ray_trace_color, pyxis_outline; set ray_trace_gain, 0.12; "
            "set ray_trace_disco_factor, 1.0; set ray_shadows, 0; "
            "set ambient, 0.48; set direct, 0.52; set specular, 0.22; set spec_power, 65")
        cmd.ray(1890, 1440)
        cmd.png(tmp_fg, dpi=300)

        with Image.open(tmp_bg) as bg, Image.open(tmp_fg) as fg:
            bg_rgba = bg.convert("RGBA")
            fg_rgba = fg.convert("RGBA")
            fg_rgba.getchannel("A").save(out_dir / f"{target}_sticks_mask.png")
            Image.alpha_composite(bg_rgba, fg_rgba).convert("RGB").save(
                out_dir / f"{target}_pocket.png", dpi=(300, 300)
            )

    cmd.show("cartoon", "rec")
    cmd.save(str(out_dir / f"{target}_pocket.pse"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--cases-json", "--pdb-dir", "--out-dir"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default="S1_B1_coral_cobalt")
    args = parser.parse_args()
    PALETTE, CONTACTS = build_palette(args.palette)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    import pymol
    pymol.finish_launching(["pymol", "-cqk"])
    from pymol import cmd
    try:
        for case in json.loads(args.cases_json.read_text(encoding="utf-8-sig")):
            render(case, args.pdb_dir, args.out_dir)
    except BaseException:
        sys.excepthook(*sys.exc_info())
        cmd.quit(1)
    else:
        cmd.quit()
