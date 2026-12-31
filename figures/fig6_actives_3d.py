"""Render Figure 6 v2.3 from the three-seed Plan A summaries and five PyMOL views.

Requires NumPy, pandas, Matplotlib, Pillow, fontTools, RDKit with FreeType, and
Arial. The five published hit pairs and the receptor numbering maps are embedded
here. Only the pocket and surface views are raster layers in the PDF.
"""

import argparse
import os
import json
from shutil import copyfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import SVGPath
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D, Bbox
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette


OUTPUT_DPI = 600
OUTPUT_NAME = "Fig6_pyxis_actives_and_3d_poses"
DEFAULT_PALETTE = "S1_B1_coral_cobalt"
INK, TEXT_SUB, MUTED = "#252829", "#3F4447", "#566873"
BORDER, GRID = "#B8C9D6", "#E6EDF2"

CENTER = dict(ha="center", va="center")
METRIC = dict(fontsize=6.9, fontweight="bold", color=INK)
TITLE = dict(fontsize=8.0, fontweight="bold", color=INK)
STYLE = {
    "font.family": "Arial", "font.size": 6.0, "text.color": INK, "text.usetex": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.bf": "Arial:bold",
    "mathtext.it": "Arial:italic", "mathtext.sf": "Arial",
    "savefig.bbox": None, "savefig.facecolor": "white", "figure.facecolor": "white",
    "figure.autolayout": False, "figure.constrained_layout.use": False,
    "axes.facecolor": "white", "axes.linewidth": 0.55, "axes.edgecolor": BORDER,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlepad": 8.0, "axes.labelcolor": TEXT_SUB,
    "axes.labelsize": 7.5, "axes.labelweight": "normal", "axes.labelpad": 2.5,
    "xtick.labelsize": 6.0, "ytick.labelsize": 6.0, "xtick.color": TEXT_SUB,
    "ytick.color": TEXT_SUB, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    "grid.color": GRID, "grid.linewidth": 0.45, "axes.grid": False,
    "legend.fontsize": 6.0, "legend.frameon": False, "image.composite_image": False,
}

PYXIS = "part1_v23_feasible_gated"
MODELS = {
    PYXIS: "Pyxis", "saturn": "Saturn", "genetic_gfn": "Genetic GFN",
    "augmented_memory": "Aug. Mem.", "geam": "GEAM", "graph_ga": "Graph GA",
    "rationalerl": "RationaleRL", "genmol": "GenMol", "reinvent": "REINVENT4",
    "graph_grpo": "Graph-GRPO", "mood": "MOOD", "freed": "FREED", "rxnflow": "RxnFlow",
}
DEEP_BINDING = {"saturn", "genmol", "graph_ga", "geam"}
TARGETS = ("PARP1", "FA7", "5HT1B", "BRAF", "JAK2")
POSE_TARGETS = ("PARP1", "JAK2", "BRAF", "5HT1B", "FA7")
SEEDS = (42, 43, 44)
RANK_COLUMNS = ["butina_050_mean", "act_scaf_050_mean", "raw_050_mean"]
TARGET_METRIC = "butina_050_mean"


@dataclass(frozen=True)
class HitPair:
    target: str
    similarity: float
    seed: int
    pyxis_smiles: str
    scores: str
    active_id: str
    affinity: str
    active_smiles: str


PAIRS = (
    HitPair(
        "PARP1 (Exact)", 1.000, 44,
        "NC(=O)c1cccc2[nH]c(-c3ccccc3F)nc12",
        "DS −8.7 · QED 0.74 · SA 2.01", "CHEMBL133353", "9.0 nM Ki",
        "NC(=O)c1cccc2[nH]c(-c3ccccc3F)nc12",
    ),
    HitPair(
        "JAK2", 0.600, 43,
        "COc1cccc(-c2cccc(C(=O)N3CCOCC3)c2)c1",
        "DS −9.6 · QED 0.87 · SA 1.72", "CHEMBL3589175", "5.7 nM IC50",
        "COc1cccc(-c2cc(C(N)=O)c3[nH]c4cc(C(=O)N5CCOCC5)ccc4c3c2)c1",
    ),
    HitPair(
        "5HT1B (Exact)", 1.000, 44,
        "c1ccc2nc(N3CCNCC3)ccc2c1",
        "DS −8.0 · QED 0.78 · SA 1.92", "CHEMBL18772", "1.0 µM Ki",
        "c1ccc2nc(N3CCNCC3)ccc2c1",
    ),
    HitPair(
        "BRAF", 0.581, 42,
        "O=C(NCc1cccnc1)Nc1cccc(-c2ccccc2)c1",
        "DS −10.4 · QED 0.76 · SA 1.67", "CHEMBL2315075", "20.9 nM IC50",
        "Nc1ncc(-c2cccnc2)c2scc(-c3cccc(NC(=O)NCc4ccccc4)c3)c12",
    ),
    HitPair(
        "FA7", 0.390, 44,
        "O=C1COc2ccc(NC(=O)c3c(F)ccc4c3CCCC4)cc2N1",
        "DS −8.9 · QED 0.88 · SA 2.40", "CHEMBL177450", "470 nM Ki",
        "CC(NC(=O)CNC(=O)Nc1ccc(C(=N)N)c(F)c1)c1ccc2c(c1)NC(=O)CO2",
    ),
)

# Chain A docking-file residue IDs -> sequence-verified receptor numbering.
CANONICAL_RES = {
    "PARP1": dict(HIS201="His862", GLY202="Gly863", SER203="Ser864", TRP200="Trp861",
                  ARG217="Arg878", TYR235="Tyr896", PHE236="Phe897", ALA237="Ala898",
                  LYS242="Lys903", SER243="Ser904", TYR246="Tyr907", GLU327="Glu988",
                  ALA219="Ala880", PRO220="Pro881", ILE211="Ile872", LEU216="Leu877",
                  ILE218="Ile879", TYR228="Tyr889", ARG204="Arg865"),
    "JAK2": dict(LEU14="Leu855", VAL22="Val863", ALA39="Ala880", LYS41="Lys882",
                 MET83="Met929", GLU84="Glu930", TYR85="Tyr931", LEU86="Leu932",
                 ARG134="Arg980", LEU137="Leu983", ASP148="Asp994", ASN18="Asn859",
                 ARG92="Arg938"),
    "BRAF": dict(ILE16="Ile463", VAL24="Val471", ALA34="Ala481", LYS36="Lys483",
                 GLU54="Glu501", LEU67="Leu514", TRP84="Trp531", CYS85="Cys532",
                 SER88="Ser535", PHE136="Phe583", ASP147="Asp594", ILE80="Ile527"),
    "5HT1B": dict(ASP92="Asp129", ILE93="Ile130", TRP88="Trp125", TRP23="Trp327",
                  PHE26="Phe330", PHE27="Phe331", PHE5="Phe351", TYR72="Tyr109",
                  VAL4="Val200", VAL5="Val201", ALA20="Ala216"),
    "FA7": dict(HIS41="His57", ASP182="Asp189", LYS185="Lys192", SER188="Ser195",
                VAL206="Val213", SER207="Ser214", TRP208="Trp215", GLY209="Gly216",
                GLY211="Gly218", LEU25="Leu41", LYS45="Lys60a"),
}


@dataclass(frozen=True)
class ContactStyle:
    key: str
    column: str
    threshold: int
    tag: str
    label: str
    color: str
    dash: str


def apply_palette(name):
    global ROSE, ROSE_LIGHT, ROSE_BG, BLUE, BLUE_BG, BLUE_MID, MIST, SAGE, SAGE_BG, TEAL
    global OCHRE, OCHRE_DARK, OCHRE_BG, SLATE, SLATE_LIGHT, SLATE_BG
    global PI_STACK, H_BOND, PI_CATION, HALOGEN, DOMINANCE, CONTACTS, ACTIVE_CMAP, MCS_TINTS

    p = get_palette(name)
    ROSE, ROSE_LIGHT, ROSE_BG = p["HERO"], p["HERO_LIGHT"], p["HERO_BG"]
    BLUE, BLUE_BG = p["PRIMARY"], p["PRIMARY_BG"]
    BLUE_MID, MIST = p["PRIMARY_MID"], p["PRIMARY_MIST"]
    SAGE, SAGE_BG, TEAL = p["POSITIVE"], p["POSITIVE_BG"], p["TEAL"]
    OCHRE, OCHRE_DARK, OCHRE_BG = p["WARN"], p["WARN_DARK"], p["WARN_BG"]
    SLATE, SLATE_LIGHT, SLATE_BG = p["SLATE"], p["SLATE_LIGHT"], p["SLATE_BG"]

    cation_color = ROSE_LIGHT if name.startswith(("S1_", "S2_")) else OCHRE_DARK
    PI_STACK = ContactStyle("pipi", "pct_pipi", 25, "π–π", "π–π", BLUE, "-.")
    H_BOND = ContactStyle("hbonds", "pct_hbond", 18, "HB", "H-bond", SAGE, "--")
    PI_CATION = ContactStyle("pication", "pct_pication", 20, "π+", "π+", cation_color, ":")
    HALOGEN = ContactStyle("halogen", "pct_halogen", 12, "X–O", "X–O", OCHRE, ":")
    # The first satisfied threshold defines the hotspot colour.
    DOMINANCE = (PI_STACK, H_BOND, PI_CATION, HALOGEN)
    CONTACTS = (H_BOND, PI_STACK, HALOGEN, PI_CATION)
    ACTIVE_CMAP = LinearSegmentedColormap.from_list("pyxis_active", list(p["HEATMAP_STOPS"]))
    MCS_TINTS = p["MCS_PYXIS"], p["MCS_ACTIVE"]


apply_palette(DEFAULT_PALETTE)


def canonical_residue(target, raw):
    chain, _, code = raw.strip().rpartition(":")
    table = CANONICAL_RES[target]
    if chain and chain.upper() != "A":
        return None
    return table.get(code.upper(), code if code in table.values() else None)


def read_csv(path, columns):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    return frame


def read_arm_metrics(path, metrics):
    frame = read_csv(path, ["arm", *metrics])
    frame["arm"] = frame.arm.str.strip()
    plan = frame.loc[frame.arm.isin(MODELS)].set_index("arm")
    if not plan.index.is_unique:
        raise ValueError(f"{path}: duplicate Plan A arm")
    values = plan.reindex(index=list(MODELS), columns=metrics).apply(pd.to_numeric)
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError(f"{path}: all 13 Plan A arms need finite, nonnegative metrics")
    return values


def load_recovery(global_csv, target_csv, scaffold_050_csv=None):
    """Use the bioactive series ranking for the bars and heatmap."""
    stats = ["mean", "sd", *(f"s{s}" for s in SEEDS)]
    metrics = [f"butina_050_{stat}" for stat in stats]
    metrics += ["targets_butina_050_mean", "act_scaf_050_mean", "raw_050_mean"]
    ranked = read_arm_metrics(global_csv, metrics)
    ranked = ranked.sort_values(RANK_COLUMNS, ascending=False, kind="stable")

    frame = read_csv(target_csv, ["arm", "target", TARGET_METRIC])
    frame["arm"], frame["target"] = frame.arm.str.strip(), frame.target.str.strip().str.upper()
    frame = frame.loc[frame.arm.isin(MODELS) & frame.target.isin(TARGETS)]
    matrix = (frame.pivot(index="arm", columns="target", values=TARGET_METRIC)
              .reindex(index=ranked.index, columns=TARGETS).to_numpy(dtype=float))
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{target_csv}: need one nonnegative value for each Plan A arm and target")
    return ranked, matrix


def load_docking(cases_json, hotspots_csv):
    records = json.loads(cases_json.read_text(encoding="utf-8-sig"))
    cols = ["pct_any", *(style.column for style in DOMINANCE)]
    frame = read_csv(hotspots_csv, ["target", "residue", *cols])
    frame["target"] = frame.target.str.strip().str.upper()
    frame = frame.loc[frame.target.isin(POSE_TARGETS)].copy()
    frame[cols] = frame[cols].apply(pd.to_numeric)
    if not np.isfinite(frame[cols]).all().all() or ((frame[cols] < 0) | (frame[cols] > 100)).any().any():
        raise ValueError(f"{hotspots_csv}: contact percentages must be between 0 and 100")
    if "n_poses" in frame and not pd.to_numeric(frame.n_poses).eq(150).all():
        raise ValueError(f"{hotspots_csv}: the three-seed Top-50 summary requires 150 poses/target")
    cases, hotspots = {}, {}
    for target in POSE_TARGETS:
        matches = [c for c in records if c["target"].strip().upper() == target]
        if not matches:
            raise ValueError(f"{cases_json}: missing flagship for {target}")
        cases[target] = min(matches, key=lambda c: float(c["docking_affinity"]))
        rows = frame.loc[frame.target == target].copy()
        rows["canonical"] = [canonical_residue(target, raw) for raw in rows.residue]
        rows = rows.dropna(subset=["canonical"])
        if rows.canonical.duplicated().any() or len(rows) < 3:
            raise ValueError(f"{hotspots_csv}: expected distinct canonical anchors for {target}")
        hotspots[target] = rows.nlargest(3, "pct_any", keep="first")
    return cases, hotspots


def plot_seed_bars(ax, ranked):
    """Draw bioactive series counts, including all three seeds at zero."""
    root = "butina_050_"
    ax.set_xlim(0, 27)
    ax.set_xticks([0, 5, 10, 15, 20])
    for y, (arm, row) in enumerate(ranked.iterrows()):
        mean, sd = row[root + "mean"], row[root + "sd"]
        seeds = [row[root + f"s{s}"] for s in SEEDS]
        pyxis = arm == PYXIS
        if mean or sd:
            if pyxis:
                color, alpha = ROSE, 1.0
            elif arm in DEEP_BINDING:
                color, alpha = BLUE, 0.88
            else:
                color, alpha = MIST, 0.92
            ax.barh(y, mean, height=0.58, color=color, alpha=alpha,
                    edgecolor="none", zorder=2)
            ax.errorbar(mean, y, xerr=sd, fmt="none", ecolor=TEXT_SUB, elinewidth=0.60,
                        capsize=1.35, capthick=0.60, zorder=3)
        ax.plot(seeds, y + np.array([-0.26, 0, 0.26]), ls="none", marker="o", ms=2.3,
                mfc="white", mec=INK, mew=0.45, clip_on=False, zorder=4)
        label = f"{mean:.1f} ± {sd:.1f}" if mean > 0 else "0.0"
        if mean > 0:
            label += f" ({row['targets_butina_050_mean']:.1f}/5)"
        ax.annotate(label, (max(mean + sd, *seeds), y), xytext=(3.8, 0),
                    textcoords="offset points", va="center", fontsize=5.4,
                    color=ROSE if pyxis else TEXT_SUB, weight="bold" if pyxis else "normal",
                    zorder=5)

    ax.legend(handles=[
        Patch(facecolor=BLUE, alpha=0.88, label="Top-5% DS ≤ −10.0"),
        Patch(facecolor=MIST, alpha=0.92, label="Other baselines"),
    ], loc="lower right", bbox_to_anchor=(0.99, 0.015), fontsize=5.3,
        handlelength=0.9, handleheight=0.7, handletextpad=0.45,
        labelspacing=0.35, frameon=False)
    ax.set_yticks(range(len(ranked)), [MODELS[a] for a in ranked.index])
    ax.tick_params(axis="y", length=0, pad=3.2, labelsize=5.8)
    for label in ax.get_yticklabels():
        label.set(rotation=0, ha="right", va="center")
    ax.get_yticklabels()[ranked.index.get_loc(PYXIS)].set(color=ROSE, fontweight="bold")
    ax.set_xlabel("Bioactive series / 3k (Mean ± SD)", **METRIC)


DEFAULT_TOPK = (Path(os.environ.get("PYXIS_RESULTS_DIR", "./results")) / "fig6_v2_data"
                / "fig6_v24_3k_topk_bioactive_curve.csv")


def plot_topk_curve(ax, topk_df):
    ks = [50, 100, 150, 200, 300, 500]
    styles = [
        (PYXIS, ROSE, 1.45, "-", "o", 3.6),
        ("augmented_memory", SAGE, 1.00, "--", "D", 3.1),
        ("genetic_gfn", BLUE_MID, 1.00, "-.", "^", 3.2),
        ("saturn", SLATE, 1.00, "--", "o", 3.1),
        ("genmol", BLUE, 0.95, "-", "s", 2.9),
        ("geam", OCHRE, 0.95, ":", "v", 3.0),
        ("graph_ga", TEAL, 0.95, ":", "p", 3.0),
    ]
    data = topk_df.rename(columns=lambda c: c.strip().lower())

    def column(*names):
        for key in names:
            if key in data:
                return data[key]
        raise ValueError(f"Top-K CSV needs one of {names}, found {list(data)}")

    frame = pd.DataFrame({
        "arm": column("arm", "model").str.strip(),
        "k": pd.to_numeric(column("k", "top_k", "topk", "top_k_per_target", "topk_per_target"), errors="coerce"),
    })
    for stat in ("mean", "sd"):
        frame[stat] = pd.to_numeric(column(*(prefix + stat for prefix in (
            "topk_butina_050_", "butina_050_", "bioactive_series_", "series_", ""))))
    ax.set(xlim=(30, 575), ylim=(-0.4, 13.8), xticks=[50, 100, 200, 300, 500],
           yticks=[0, 3, 6, 9, 12])
    ax.set_xlabel("Top-K strict hits / target", **METRIC)
    ax.set_ylabel("Bioactive series", **METRIC)
    ax.grid(False)
    ax.axvline(100, color=BORDER, lw=0.70, ls="--", zorder=0)
    endpoints = []
    for arm, color, lw, ls, marker, ms in styles:
        rows = frame.loc[frame.arm.eq(arm) & frame.k.isin(ks)].set_index("k")
        if not rows.index.is_unique:
            raise ValueError(f"Duplicate Top-K values for {arm}")
        mean, sd = rows.reindex(ks)[["mean", "sd"]].to_numpy(dtype=float).T
        hero = arm == PYXIS
        values = np.concatenate([mean, sd]) if hero else mean
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Expected finite nonnegative Top-K data for {arm} at {ks}")
        if hero:
            ax.fill_between(ks, mean - sd, mean + sd, color=color, alpha=0.14, lw=0)
        ax.plot(ks, mean, color=color, lw=lw, ls=ls, marker=marker, ms=ms,
                mfc=color if hero else "white", mec="white" if hero else color,
                mew=0.6 if hero else 0.75, label=MODELS[arm], zorder=4 if hero else 2)
        endpoints.append((mean[-1], color, hero))

    # Pack close labels around their true endpoints, keeping the numbers unchanged.
    endpoints.sort(key=lambda e: e[0])
    ys = np.array([e[0] for e in endpoints])
    height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    gap = max(0.6, 7.2 * np.ptp(ax.get_ylim()) / height_pt)
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - gap)
    for i, (value, color, hero) in enumerate(endpoints):
        ys[i] = max(ys[i], ys[i - 1] + gap if i else 0.05)
        ax.annotate(f"{value:.1f}", (500, ys[i]), xytext=(3.5, 0), textcoords="offset points",
                    va="center", fontsize=5.6, color=color, weight="bold" if hero else "normal")
    legend = ax.legend(loc="upper left", ncol=2, fontsize=5.0, handlelength=1.8,
                       handletextpad=0.4, columnspacing=0.9, labelspacing=0.35,
                       frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    legend.get_texts()[0].set(color=ROSE, weight="bold")


def _relative_luminance(color):
    rgb = np.asarray(to_rgb(color))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ (0.2126, 0.7152, 0.0722)


def plot_heatmap(ax, ranked, matrix):
    ax.set_title("b  Per-target bioactive series", loc="left", pad=6.0, va="bottom", **TITLE)
    edges = np.arange(len(TARGETS) + 1) - 0.5
    mesh = ax.pcolormesh(edges, np.arange(len(ranked) + 1) - 0.5, matrix, vmin=0, vmax=6.5,
                         cmap=ACTIVE_CMAP, shading="flat", edgecolors="white", linewidth=0.45)
    # At this background luminance, white and INK have equal contrast.
    white_threshold = np.sqrt(1.05 * (_relative_luminance(INK) + 0.05)) - 0.05
    for (row, col), value in np.ndenumerate(matrix):
        dark_cell = _relative_luminance(mesh.to_rgba(value)) < white_threshold
        ax.text(col, row, f"{value:.1f}" if value else "0", fontsize=5.5, **CENTER,
                color="white" if dark_cell else (INK if value else SLATE_LIGHT))
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xticks(range(len(TARGETS)), TARGETS)
    ax.tick_params(axis="x", length=0, pad=4.4, labelsize=5.6)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_xlabel("Target (Butina T = 0.40)", **METRIC)
    for spine in ax.spines.values():
        spine.set_visible(False)


def aligned_pair(pair, aspect):
    """Constrain the hit to the active's MCS coordinates, then rotate both together."""
    hit, active = (Chem.MolFromSmiles(s) for s in (pair.pyxis_smiles, pair.active_smiles))
    if hit is None or active is None:
        raise ValueError(f"{pair.target}: invalid structure in the representative pair")
    result = rdFMCS.FindMCS([hit, active], ringMatchesRingOnly=True, completeRingsOnly=True, timeout=2)
    core = Chem.MolFromSmarts(result.smartsString)
    if core is None or not core.GetNumBonds():
        raise ValueError(f"{pair.target}: no shared core for the paired depiction")
    matches = [m.GetSubstructMatch(core) for m in (hit, active)]
    if not all(matches):
        raise ValueError(f"{pair.target}: the shared core must match both structures")
    # Use the sampled native layout on releases without a scoped CoordGen preference.
    engine = rdDepictor.UsingCoordGen(True) if hasattr(rdDepictor, "UsingCoordGen") else nullcontext()
    with engine:
        rdDepictor.Compute2DCoords(active, nFlipsPerSample=3, nSample=150, sampleSeed=42)
        rdDepictor.GenerateDepictionMatching2DStructure(hit, active, list(zip(matches[1], matches[0])))
    # CoordGen relaxes its constraints slightly. Restore the shared coordinates
    # exactly, retaining its uncrowded layout for the unmatched substituents.
    for i, j in zip(*matches):
        hit.GetConformer().SetAtomPosition(i, active.GetConformer().GetAtomPosition(j))

    # Orient both molecules together for the representative slot aspect.
    coords = [m.GetConformer().GetPositions()[:, :2] for m in (hit, active)]
    angles = np.deg2rad(np.arange(-90, 90, 3))
    rotations = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in angles]

    def span(rotation):
        return max(np.max(np.ptp(xy @ rotation, axis=0) / [aspect, 1]) for xy in coords)

    rotation = min(rotations, key=span)
    for mol, xy in zip((hit, active), coords):
        for i, (x, y) in enumerate(xy @ rotation):
            mol.GetConformer().SetAtomPosition(i, (x, y, 0.0))
    return (hit, active), core, matches


def svg_path(element):
    """Translate an SVG shape (including Arial atom glyphs) to a Bézier path."""
    svg, pen = SVGPath(), RecordingPen()
    svg.root = element
    svg.draw(pen)
    codes = {"moveTo": MplPath.MOVETO, "lineTo": MplPath.LINETO,
             "qCurveTo": MplPath.CURVE3, "curveTo": MplPath.CURVE4}
    vertices, commands = [], []
    for command, points in pen.value:
        if command == "closePath":
            vertices.append((0, 0))  # CLOSEPOLY ignores its vertex.
            commands.append(MplPath.CLOSEPOLY)
        elif points:
            vertices.extend(points)
            commands.extend([codes[command]] * len(points))
    return MplPath(vertices, commands) if vertices else None


def molecule_paths(mol, core, match, tint, arial):
    # A generous viewport and fixed bond length give both SVGs the same units.
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    drawer = rdMolDraw2D.MolDraw2DSVG(1200, 800)
    opts = drawer.drawOptions()
    rdMolDraw2D.SetACS1996Mode(opts, rdMolDraw2D.MeanBondLength(mol))
    opts.clearBackground = False
    opts.fontFile = arial
    opts.fixedBondLength = 35
    opts.bondLineWidth = 2.4
    opts.fixedFontSize = 18
    opts.fillHighlights = True
    opts.highlightRadius = 0.18
    opts.highlightBondWidthMultiplier = 7
    opts.prepareMolsBeforeDrawing = False
    opts.updateAtomPalette({1: to_rgb(INK), 6: to_rgb(INK), 7: to_rgb("#2D5D9B"),
                            8: to_rgb("#C03946"), 9: to_rgb("#3D7A5A"), 16: to_rgb(OCHRE),
                            17: to_rgb("#3D7A5A"), 35: to_rgb("#A54451")})
    bonds = [mol.GetBondBetweenAtoms(match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]).GetIdx()
             for b in core.GetBonds()]
    drawer.DrawMolecule(mol, highlightAtoms=list(match), highlightBonds=bonds,
                        highlightAtomColors=dict.fromkeys(match, tint), highlightBondColors=dict.fromkeys(bonds, tint))
    drawer.FinishDrawing()
    paths = []
    for element in ElementTree.fromstring(drawer.GetDrawingText()):
        if element.tag.rsplit("}", 1)[-1] == "text":
            raise RuntimeError("RDKit's FreeType SVG backend is required for vector atom labels")
        path = svg_path(element)
        if path is not None:
            style = dict(element.attrib)
            style.update(item.split(":", 1) for item in element.get("style", "").split(";") if item)
            paths.append((path, style))
    return paths, Bbox.union([path.get_extents() for path, _ in paths])


def draw_vector_pair(ax, pair, arial):
    """Place all bonds, highlights and atom labels as editable PDF paths."""
    pt_per_unit = ax.bbox.size * 72 / ax.figure.dpi / 100
    slots = pt_per_unit * np.array([[93.5, 29.8], [93.5, 29.8]])
    mols, core, matches = aligned_pair(pair, 93.5 / 27.5)
    drawings = [molecule_paths(m, core, match, tint, arial)
                for m, match, tint in zip(mols, matches, MCS_TINTS)]
    slot_scales = [0.98 * np.min(slot_i / box.size) for slot_i, (_, box) in zip(slots, drawings)]
    shared_scale = min(slot_scales)
    for (paths, box), slot_scale, center_y in zip(drawings, slot_scales, (66.8, 26.2)):
        mol_scale = min(slot_scale, 1.30 * shared_scale)
        transform = (Affine2D().translate(-box.x0 - box.width / 2, -box.y0 - box.height / 2)
                     .scale(mol_scale / pt_per_unit[0], -mol_scale / pt_per_unit[1])
                     .translate(50, center_y) + ax.transData)
        for path, style in paths:
            stroke = float(style.get("stroke-width", "1").rstrip("px"))
            ax.add_patch(PathPatch(path, transform=transform, facecolor=style.get("fill", "black"),
                                   edgecolor=style.get("stroke", "none"),
                                   linewidth=np.clip(mol_scale * stroke, 0.45, 0.86),
                                   capstyle="round", joinstyle="round", snap=False, zorder=2))


def draw_card(ax, pair, arial):
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()
    exact = pair.similarity >= 0.999
    ax.add_patch(FancyBboxPatch((0.6, 0.5), 98.8, 99, boxstyle="round,pad=0,rounding_size=2.8",
                                fc="white", ec=ROSE if exact else BORDER, lw=1.05 if exact else 0.65))
    ax.text(4.7, 92.3, pair.target, va="center", fontsize=6.2, weight="bold", color=ROSE if exact else INK)
    ax.text(95, 92.3, f"T = {pair.similarity:.3f}", ha="right", va="center", fontsize=5.6, weight="bold",
            color="white" if exact else ROSE,
            bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.8", fc=ROSE if exact else ROSE_BG, ec="none"))
    ax.text(4.7, 85.6, "Pyxis", va="center", fontsize=5.4, weight="bold", color=ROSE)
    ax.plot([4.7, 95.3], [49.0, 49.0], color=BORDER, lw=0.5, ls=(0, (3, 2.2)))
    ax.text(4.7, 44.6, f"Active · {pair.active_id}", va="center", fontsize=5.4, weight="bold", color=BLUE)
    ax.text(50, 5.6, f"{pair.affinity} (ChEMBL/BindingDB)", fontsize=5.2, color=MUTED, **CENTER,
            bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.8", fc=SLATE_BG, ec="none"))
    draw_vector_pair(ax, pair, arial)


def _stick_grid(meta, mask_path):
    h, w = 240, 315
    v, u = np.mgrid[1:0:240j, 0:1:315j]
    if mask_path.is_file():
        with Image.open(mask_path) as image:
            alpha = image.convert("L").resize((w, h), Image.Resampling.BOX)
            stick_occ = np.asarray(alpha) > 20
    else:
        stick_occ = np.zeros((h, w), dtype=bool)
        for x, y in meta["stick_uv"]:
            stick_occ |= ((u - x) * w) ** 2 + ((v - y) * h) ** 2 <= 5 ** 2
    padded = np.pad(stick_occ, 9)
    stick_pad = np.zeros_like(stick_occ)
    for dy in range(-9, 10):
        for dx in range(-9, 10):
            if dx * dx + dy * dy <= 81:
                stick_pad |= padded[9 + dy:9 + dy + h, 9 + dx:9 + dx + w]
    # Flush columns may use the horizontal margin, but never cover the UI or sticks.
    fixed = (((u <= 0.245) & (v <= 0.315)) | (v < 0.04) | (v > 0.95))
    ui_occ = fixed | (u < 0.03) | (u > 0.97)
    return stick_occ, stick_pad | ui_occ, ui_occ, stick_pad | fixed


@dataclass
class _Callout:
    score: float
    center: np.ndarray
    box: Bbox
    line: MplPath
    hits: int
    near: int
    tip_r: float
    grazed: frozenset
    ha: str
    text_x: float
    is_side: bool

    def pair_penalty(self, other):
        if self.box.padded(0.020).overlaps(other.box):
            return 30000
        if (self.line.intersects_path(other.line, filled=False)
                or self.line.intersects_bbox(other.box, filled=True)
                or other.line.intersects_bbox(self.box, filled=True)):
            return 15000
        # This directional cost is already included once in the candidate score.
        return 400.0 if tuple(other.line.vertices[-1]) in self.grazed else 0


def place_free_callouts(ax, target, meta, mask_path):
    X_LEFT, X_RIGHT = 0.034, 0.966
    residues = meta["residues"]
    anchors = np.asarray([(r.get("anchor_u", r.get("u")), r.get("anchor_v", r.get("v")))
                          for r in residues], dtype=float)
    lig_center = np.asarray(meta.get("lig_center_uv", [0.5, 0.5]))
    lig_uv = np.asarray(meta.get("lig_uv", [])).reshape(-1, 2)
    stick_occ, forbidden, ui_occ, _ = _stick_grid(meta, mask_path)
    h, w = stick_occ.shape

    def pixels(points):
        x, y = np.rint(points * [w - 1, h - 1]).astype(int).T
        return np.clip(h - 1 - y, 0, h - 1), np.clip(x, 0, w - 1)

    def blocked(points):
        return np.any(np.sum((points[:, None] - lig_uv) ** 2, axis=2) < 0.016 ** 2, axis=1)

    renderer = ax.figure.canvas.get_renderer()
    inverse = ax.transAxes.inverted()
    labels, candidates = [], {}
    centers = np.array(np.meshgrid(np.linspace(0.08, 0.92, 26),
                                   np.linspace(0.08, 0.92, 20))).reshape(2, -1).T

    def box_penalty(low, high):
        if np.any(low < [0.025, 0.035]) or np.any(high > [0.975, 0.955]):
            return 25000
        x0, y0 = np.floor(low * [w - 1, h - 1]).astype(int)
        x1, y1 = np.ceil(high * [w - 1, h - 1]).astype(int)
        return 25000 if forbidden[h - 1 - y1:h - y0, x0:x1 + 1].any() else 0

    for i, (r, anchor) in enumerate(zip(residues, anchors)):
        label = canonical_residue(target, r["label"])
        if label is None:
            raise ValueError(f"{target}: no canonical number for {r['label']}")
        style = dict(transform=ax.transAxes, clip_on=True, zorder=5, **CENTER)
        name = ax.text(0, 0, label, fontsize=5.3, fontweight="bold", color=INK, **style)
        dist = ax.text(0, 0, r.get("dist_text", ""), fontsize=4.7, color=TEXT_SUB, **style)
        nb, db = [t.get_window_extent(renderer).transformed(inverse) for t in (name, dist)]
        half = np.array([max(nb.width, db.width), nb.height + db.height]) / 2
        labels.append((name, dist, db.height / 2, nb.height / 2))
        radial = anchor - lig_center
        radial /= max(np.linalg.norm(radial), 1e-9)
        tip_r = 0.055 if r.get("primary_kind") == "pipi" else 0.035
        others = np.delete(anchors, i, axis=0)
        options = []
        au, av = anchor

        def placements():
            if au <= 0.56:
                for cy in np.linspace(0.33, 0.83, 34):
                    yield "left", X_LEFT, np.array([X_LEFT + half[0], cy])
            if au >= 0.44:
                for cy in np.linspace(0.09, 0.89, 38):
                    yield "right", X_RIGHT, np.array([X_RIGHT - half[0], cy])
            for center in centers:
                yield "center", center[0], center

        for ha, text_x, center in placements():
            low, high = center - half, center + half
            side = ha != "center"
            if box_penalty(low, high):
                continue
            dy = abs(center[1] - av)
            if side:
                edge = np.array([high[0] if ha == "left" else low[0], center[1]])
                if dy > 0.24 or (au < edge[0] if ha == "left" else au > edge[0]):
                    continue
            else:
                edge = np.clip(anchor, low, high)
            length = np.linalg.norm(anchor - edge)
            if length <= 0.012 or (side and length > 0.46):
                continue
            direction = (anchor - edge) / length
            start = edge + 0.012 * direction
            stop = anchor - tip_r * direction
            # A very short leader may lie entirely inside the excluded tip.
            span = length - 0.012 - tip_r
            samples = np.linspace(start, stop, 55 if span > 0 else 0)
            idx = pixels(samples)
            if ui_occ[idx].any():
                continue
            hits = np.count_nonzero(stick_occ[idx])
            near = np.count_nonzero(blocked(samples))
            # Project each other dot onto the finite segment outside the tip.
            grazed = frozenset()
            if span > 0:
                along = np.clip((others - start) @ direction, 0, span)
                closest = start + along[:, None] * direction
                close = np.linalg.norm(others - closest, axis=1) < 0.032
                grazed = frozenset(map(tuple, others[close]))
            score = 1000.0 * hits + 500.0 * near + 400.0 * bool(grazed)
            if side:
                wrong_side = (ha == "left" and au > 0.50) or (ha == "right" and au < 0.50)
                score += 24.0 * dy + 10.0 * length + (10.0 if wrong_side else 0.0)
            else:
                distance = np.linalg.norm(center - anchor)
                outward_cos = (center - anchor) @ radial / distance
                other = np.linalg.norm(others - center, axis=1)
                score += (140.0 + 26.0 * distance + 12.0 * max(0, 0.075 - distance)
                          - 3.5 * outward_cos + 80.0 * np.maximum(0, 0.07 - other).sum())
            options.append(_Callout(score, center, Bbox.from_extents(*low, *high),
                                    MplPath([start, anchor]), hits, near, tip_r, grazed,
                                    ha, text_x, side))
        candidates[i] = sorted(options, key=lambda opt: opt.score)

    def compact(pool):
        kept = []
        for opt in pool:
            same = [p for p in kept if p.ha == opt.ha]
            if len(same) >= (8 if opt.is_side else 6):
                continue
            if opt.is_side:
                spaced = all(abs(opt.center[1] - p.center[1]) >= 0.032 for p in same)
            else:
                spaced = all(np.linalg.norm(opt.center - p.center) >= 0.055 for p in same)
            if spaced:
                kept.append(opt)
                # Allow two extra slots when both columns crowd out fallbacks.
                if len(kept) >= 16 and sum(not p.is_side for p in kept) >= 2:
                    break
        return kept

    def solve(pools):
        order = sorted(pools, key=lambda i: len(pools[i]))
        if any(not pools[i] for i in order):
            return None
        # Independent cheapest remaining placements bound every completion.
        bound = [0.0] * (len(order) + 1)
        for k in reversed(range(len(order))):
            bound[k] = bound[k + 1] + pools[order[k]][0].score
        partial = {}
        best_chosen, best_total = None, float("inf")

        def search(k, total):
            nonlocal best_chosen, best_total
            if k == len(order):
                best_chosen, best_total = partial.copy(), total
                return
            i = order[k]
            for opt in pools[i]:
                subtotal = total + opt.score
                if subtotal + bound[k + 1] >= best_total:
                    break
                if any(opt.pair_penalty(p) > 400.0 for p in partial.values()):
                    continue
                partial[i] = opt
                search(k + 1, subtotal)
                del partial[i]

        search(0, 0.0)
        return best_chosen

    chosen = solve({i: compact(opts) for i, opts in candidates.items()})
    if chosen is None:
        chosen = solve(candidates)
    if chosen is None:
        raise ValueError(f"{target}: no nonintersecting callout layout")

    counts = []
    for i, opt in chosen.items():
        name, dist, up, down = labels[i]
        name.set_ha(opt.ha)
        dist.set_ha(opt.ha)
        x, y = opt.text_x, opt.center[1]
        name.set_position((x, y + up))
        dist.set_position((x, y - down))
        start, anchor = opt.line.vertices
        counts.append(opt.hits)
        # A buried anchor can have no unobstructed straight route. Leave gaps
        # behind foreground sticks, checking at subpixel spacing even for long lines.
        path = np.linspace(start, anchor, 1 + 4 * max(w, h))
        tip = np.linalg.norm(path - anchor, axis=1) < opt.tip_r
        hidden = (stick_occ[pixels(path)] | blocked(path)) & ~tip
        # Keep only the endpoints of each visible run in the vector PDF.
        transitions = np.flatnonzero(np.diff(np.r_[False, ~hidden, False]))
        for first, end in transitions.reshape(-1, 2):
            if end - first > 1:
                ax.plot(*path[[first, end - 1]].T, transform=ax.transAxes, color="#7A8A96",
                        lw=0.52, solid_capstyle="butt", clip_on=True, zorder=4)
        ax.plot(*anchor, transform=ax.transAxes, marker="o", ms=2.6,
                mfc=residues[i].get("color_hex", INK), mec="white", mew=0.45, zorder=5)
    print(f"{target}: leader_stick_hits={sum(counts)} side={sum(o.is_side for o in chosen.values())}/{len(chosen)}", flush=True)


def frame_image(ax, pixels):
    ax.imshow(pixels, extent=(0, 1, 0, 1), origin="upper", aspect="auto", interpolation="none")
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, color=BORDER, linewidth=0.6)


def plot_pose(ax, target, case, pymol_dir):
    stem = target.lower()
    active_id = case.get("active_id")
    if target == "PARP1" and active_id:
        title = f"PARP1 · Exact Active ({active_id}, 9.0 nM)"
        color = ROSE
    elif target == "5HT1B" and active_id:
        title = f"5HT1B · Exact Active ({active_id}, 1.0 µM)"
        color = ROSE
    else:
        delta = case["docking_affinity"] - case["active_median"]
        signed = f"{delta:+.1f}".replace("-", "−")
        title = f"{target} · Top-1 Strict (ΔDS {signed})"
        color = INK
    ax.set_title(title, loc="left", fontsize=6.6, pad=2.5, color=color)
    meta = json.loads((pymol_dir / f"{stem}_pocket_meta.json").read_text(encoding="utf-8-sig"))
    with Image.open(pymol_dir / f"{stem}_pocket.png") as source:
        image = source.convert("RGB")
    frame_image(ax, np.asarray(image))
    place_free_callouts(ax, target, meta, pymol_dir / f"{stem}_sticks_mask.png")
    inset = ax.inset_axes([0.015, 0.016, 0.205, 0.270])
    with Image.open(pymol_dir / f"{stem}_surface.png") as source:
        frame_image(inset, np.asarray(source.convert("RGB")))
    inset.text(0.045, 0.975, "Surface", transform=inset.transAxes, va="top", fontsize=4.6,
               color=MUTED, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))


def plot_hotspots(fig, cell, hotspots, cases):
    bounds = cell.get_position(fig)
    height_pt = fig.get_figheight() * 72
    # Keep the group and residue columns in the gutter. Reserve a separate
    # 9-point line below the title for the hotspot key.
    ax = fig.add_axes([bounds.x0 + 0.094, bounds.y0, bounds.width - 0.094,
                       bounds.height - 9 / height_pt], label="F")
    fig.text(bounds.x0, bounds.y1 + 2.5 / height_pt, "f  3D pocket contact hotspots",
             ha="left", va="bottom", **TITLE)
    handles = [Patch(facecolor=BLUE, label="π–π"), Patch(facecolor=MIST, label="Hydroph."),
               Line2D([], [], marker="o", ms=2.6, ls="none", color=ROSE, label="Flagship")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(bounds.x0, bounds.y1 - 3.2 / height_pt),
               ncol=3, fontsize=5.3, handlelength=1.15, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)

    positions, names = [], []
    for group, target in enumerate(POSE_TARGETS):
        start = group * (3 + 0.55)
        engaged = {canonical_residue(target, hit["residue"]) for hits in cases[target]["interactions"].values()
                   for hit in hits}
        ax.annotate(target, xy=(bounds.x0, start + 1), xycoords=(fig.transFigure, "data"),
                    ha="left", va="center", fontsize=5.3, weight="bold", color=INK)
        for offset, row in enumerate(hotspots[target].itertuples()):
            y = start + offset
            positions.append(y)
            names.append(row.canonical)
            style = next((s for s in DOMINANCE if getattr(row, s.column) >= s.threshold), None)
            pct = row.pct_any
            ax.barh(y, pct, height=0.78, color=style.color if style else MIST, edgecolor="none")
            if style:
                ax.text(pct - 5.8, y, style.tag, va="center", ha="right", fontsize=4.8,
                        color="white" if style == PI_STACK else INK)
            percent = f"{pct:.0f}"
            ax.text(pct + 1.8, y, f"{percent}%", va="center", fontsize=5.1, color=TEXT_SUB)
            if row.canonical in engaged:
                ax.plot(-3.5, y, "o", ms=2.5, color=ROSE, mec="none", clip_on=False)
        if group < len(POSE_TARGETS) - 1:
            ax.axhline(start + 2.775, color=GRID, lw=0.45, zorder=0)
    ax.set(xlim=(0, 118), ylim=(positions[-1] + 0.56, -0.56), xticks=[0, 50, 100])
    ax.set_yticks(positions, names)
    ax.tick_params(axis="y", length=0, pad=6.4, labelsize=5.2)
    ax.tick_params(axis="x", labelsize=5.3, pad=1.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Top-50 contact freq. (%)", fontsize=6.8, weight="bold", color=INK, labelpad=1.6)


def build_figure(ranked, matrix, cases, hotspots, pymol_dir, arial, topk_df):
    fig = plt.figure(figsize=(180 / 25.4, 222 / 25.4), dpi=150)
    recovery = GridSpec(1, 5, figure=fig, width_ratios=[145, 12, 124, 35, 139], wspace=0,
                        left=0.094, right=0.985, top=0.968, bottom=0.738)
    a = fig.add_subplot(recovery[0], label="A")
    b = fig.add_subplot(recovery[2], sharey=a, label="B")
    c = fig.add_subplot(recovery[4], label="C")
    a.set_ylim(len(ranked) - 0.5, -0.5)
    plot_seed_bars(a, ranked)
    plot_heatmap(b, ranked, matrix)
    plot_topk_curve(c, topk_df)
    title_y = b.get_position().y1 + 6.0 / (fig.get_figheight() * 72)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    c_left = c.yaxis.get_tightbbox(renderer).x0 / fig.bbox.width
    fig.text(c_left, title_y, "c  Prioritized series (Top-K)", ha="left", va="bottom", **TITLE)
    left_x = min(t.get_window_extent(renderer).x0 for t in a.get_yticklabels()) / fig.bbox.width
    fig.text(left_x, title_y, "a  Bioactive chemical series (T ≥ 0.50)", ha="left", va="bottom", **TITLE)

    fig.text(0.018, 0.692, "d  Exact recovered actives (PARP1, 5HT1B) and strict analogs matched to human actives",
             va="top", **TITLE)
    cards = GridSpec(1, 5, figure=fig, wspace=0.07, left=0.018, right=0.985, top=0.674, bottom=0.478)
    for cell, pair in zip(cards, PAIRS):
        draw_card(fig.add_subplot(cell, label=f"D {pair.target}"), pair, arial)

    fig.text(0.018, 0.451, "e  3D binding poses: exact actives & flagship hits (PyMOL)",
             va="center", **TITLE)
    handles = [Line2D([], [], color=color, lw=1.5, marker="o", ms=2.2, label=name)
               for name, color in (("Ligand", ROSE), ("Pocket", SLATE_LIGHT))]
    handles.extend(Line2D([], [], color=s.color, lw=1.1, ls=s.dash, label=s.label) for s in CONTACTS)
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(0.985, 0.451), ncol=6,
               fontsize=5.5, handlelength=1.5, handletextpad=0.38, columnspacing=1.0, borderaxespad=0)
    outer = GridSpec(2, 3, figure=fig, left=0.018, right=0.985, top=0.430, bottom=0.032,
                     wspace=0.065, hspace=0.145)
    for cell, target in zip(outer, POSE_TARGETS):
        plot_pose(fig.add_subplot(cell, label=f"E {target}"), target, cases[target], pymol_dir)
    plot_hotspots(fig, outer[1, 2], hotspots, cases)
    return fig


def render(active_global_csv, active_target_csv, cases_json, hotspots_csv, pymol_dir, out_dir,
           palette=DEFAULT_PALETTE, scaffold_050_csv=None, topk_csv=DEFAULT_TOPK):
    topk_df = pd.read_csv(topk_csv, encoding="utf-8-sig")
    apply_palette(palette)
    ranked, matrix = load_recovery(active_global_csv, active_target_csv, scaffold_050_csv)
    cases, hotspots = load_docking(cases_json, hotspots_csv)
    with plt.rc_context(STYLE):
        arial = font_manager.findfont("Arial", fallback_to_default=False)
        for face in ("Arial:bold", "Arial:italic"):
            font_manager.findfont(face, fallback_to_default=False)
        fig = build_figure(ranked, matrix, cases, hotspots, pymol_dir, arial, topk_df)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".fig6-", dir=out_dir) as staging:
                pdf = Path(staging) / f"{OUTPUT_NAME}.pdf"
                png = pdf.with_suffix(".png")
                fig.savefig(pdf, dpi=OUTPUT_DPI, bbox_inches=None)
                # Preserve the exact millimetre MediaBox before rounding for Agg.
                pixels = np.rint(fig.get_size_inches() * OUTPUT_DPI).astype(int)
                fig.set_size_inches(pixels / OUTPUT_DPI, forward=False)
                fig.savefig(png, dpi=OUTPUT_DPI, bbox_inches=None)
                destinations = {Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures")).resolve()}
                for directory in destinations - {out_dir.resolve()}:
                    directory.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(prefix=".fig6-", dir=directory) as mirror:
                        for path in (pdf, png):
                            staged = Path(mirror) / path.name
                            copyfile(path, staged)
                            staged.replace(directory / path.name)
                for path in (pdf, png):
                    path.replace(out_dir / path.name)
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topk-csv", type=Path, default=DEFAULT_TOPK,
                        help="One row per arm and K with bioactive series mean and SD")
    parser.add_argument("--active-global-csv", type=Path, required=True, help="fig6_v24_3k_global_13models.csv")
    parser.add_argument("--active-target-csv", type=Path, required=True, help="fig6_v24_3k_per_target_13models.csv")
    parser.add_argument("--scaffold-050-csv", type=Path, default=None,
                        help="Ignored, retained for backward compatibility")
    parser.add_argument("--cases-json", type=Path, required=True, help="Flagship strict cases with active_median")
    parser.add_argument("--hotspots-csv", type=Path, required=True, help="Pooled Top-50 residue contact percentages")
    parser.add_argument("--pymol-dir", type=Path, required=True, help="Pocket and surface PNGs and pocket metadata")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for the Figure 6 v2.3 PDF and PNG")
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    args = parser.parse_args()
    render(**vars(args))


if __name__ == "__main__":
    main()
