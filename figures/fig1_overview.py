"""Restyle the Pyxis workflow SVG. Rendering requires Pillow and either rsvg-convert or PyMuPDF."""

import argparse
import os
import base64
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zlib
from difflib import SequenceMatcher
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
SVG = f"{{{SVG_NS}}}"
NAME = "Fig1_pyxis_overview_workflow"
PAGE_MM = (180.0, 180.0 * 1440 / 1120)
PIXELS = (4252, 5467)
DPI = 600
TITLE_SIZES = {"25.166": "22.370", "19.756": "17.560"}
NATIVE_SVGS = {
    "S3_B2_jade_sky": "B2_jade_sky.svg",
    "S4_B5_orange_ocean": "B5_orange_ocean.svg",
}
# Consume paint-server URLs intact, including references whose IDs look like hex colors.
PAINT = re.compile(r"url\([^)]*\)|#[0-9a-f]{6}\b", re.IGNORECASE)
LABELS = {
    "18-baseline benchmark": "Multi-baseline benchmark",
    "5 targets × 3,000": "Multi-target evaluation",
    "24,107 reference actives": "Curated human actives",
    "250 docked complexes": "3D binding interactions",
    "White-box tree attribution": "Pre-docking tree attribution",
    "210,562 proposals": "Logged proposals",
    "17,259 decisions": "Leaf decisions",
    "5 grouped folds": "Tree-grouped OOF",
    "200 trees": "RF ensemble",
    "8 on-policy samples": "On-policy samples",
    "Every 600 dockings": "Periodic refresh",
    "Elites ≤380 Da": "Compact elites",
    "Prefix ≤16 heavy atoms": "Short prefixes",
    "12 leaf completions": "K leaf completions",
    "Steps 1–2": "Steps ≤ 2",
    "Steps 3–4": "Steps ≥ 4",
    "C Tree & prefixes": "Tree & prefixes",
    "D Online ExtraTrees update": "Diversity memory & log",
    "Same-leaf siblings": "Same-prefix candidates",
}
LABEL = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(s).replace(r"\ ", r"\s+") for s in LABELS) + r")(?!\w)")


def svg_colors(palette_name):
    pal = get_palette(palette_name)
    if palette_name in NATIVE_SVGS:
        return {}
    steel = palette_name == "S2_rose_steel"
    shades = {
        "#E0EAFB": pal["PRIMARY_BG"],
        "#F4F8FE": "#F4F8FB",
        "#CDDEF8 #CEDFF8": "#DCE8F2" if steel else "#DCE7F3",
        "#B9D2F4 #B5D0F4 #B0CCF2 #ADC9F1": "#BDD4E6" if steel else "#BFD5E8",
        "#A9C7EF #A2C2EC #A1C1EC #9FC0EB #9DBFEA #9CBEEA #98BBE8": "#9ABBD6",
        "#8AB1E2 #88B0E2 #87B0E1 #86AFE1 #83ADDF #81ACDF #80ABDE "
        "#7FAADE #7EAADE #7DA9DD": "#6E9AC0" if steel else pal["PRIMARY_MID"],
        "#FFF8F8": pal["HERO_BG"],
        "#F6FAF5 #ECF4EB #F1F7F0": pal["POSITIVE_BG"],
        "#F9F6ED #FCFBF6": pal["WARN_BG"],
    }
    if steel:
        shades.update({
            "#4978A9 #4877A8 #4776A6 #4675A5 #4574A4 #4574A3": pal["PRIMARY"],
            "#C45764": pal["HERO"],
            "#A54451": pal["HERO_DARK"],
        })
    return {old: new for group, new in shades.items() for old in group.split()}


def _svg_children(inner_xml):
    return list(ET.fromstring(f'<g xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}">{inner_xml}</g>'))


def _replace_children(parent, inner_xml):
    for child in list(parent):
        parent.remove(child)
    for child in _svg_children(inner_xml):
        parent.append(child)


def _png_data_uri(filename):
    path = Path(__file__).resolve().parent / "fig1_assets" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing Fig. 1 PyMOL asset: {path}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def refine_workflow_graphics(root):
    """Compact the LoRA schedule bar, update benchmark grid to 12 baselines, and upgrade schematic icons."""
    # 1. Shorten and relocate the LoRA schedule bar under Hybrid LoRA adaptation.
    lora = root.find(f".//{SVG}g[@id='lora-schedule']")
    if lora is not None:
        _replace_children(lora, """
            <text x="602" y="220.5" fill="#252829" font-family="Arial" font-size="13.2" font-weight="700" text-anchor="end">LoRA training order</text>
            <rect x="614" y="205" width="230" height="22" rx="3" fill="#E0EAFB" stroke="#B7CFE3" stroke-width="0.9" />
            <rect x="844" y="205" width="194" height="22" rx="3" fill="#4574A3" stroke="none" />
            <rect x="844" y="205" width="4" height="22" fill="#4574A3" stroke="none" />
            <text x="729" y="220.2" fill="#252829" font-family="Arial" font-size="12.0" font-weight="700" text-anchor="middle">HV-guided phase</text>
            <text x="941" y="220.2" fill="#FFFFFF" font-family="Arial" font-size="12.0" font-weight="700" text-anchor="middle">Pareto-guided phase</text>
        """)

    conns = root.find(f".//{SVG}g[@id='connections']")
    if conns is not None:
        for elem in conns:
            d = elem.get("d", "")
            pts = elem.get("points", "")
            if elem.tag == SVG + "path" and d.startswith("M947 489"):
                elem.set("d", "M947 489 L947 492 Q947 497 941 497 L761 497 Q755 497 755 501")
            elif elem.tag == SVG + "polygon" and pts == "215,506 212,500 218,500":
                elem.set("points", "755,507 752,501 758,501")
            elif elem.tag == SVG + "path" and d.startswith("M1050 532"):
                elem.set("d", "M967 532 L967 538 Q967 545 959 545 L256 545 Q248 545 248 552 L248 559")

    # 2. Update Panel E benchmark icon from 5x18 to 5x12 baselines with sleek target badges.
    bench = root.find(f".//{SVG}g[@data-illustration='benchmark-design']")
    if bench is not None:
        parts = []
        for yc in (6.3, 18.8, 31.3, 43.8, 56.3):
            parts.append(
                f'<circle cx="11.5" cy="{yc:.1f}" r="4.5" fill="#E0EAFB" stroke="#4574A3" stroke-width="1.05" />'
                f'<circle cx="13.0" cy="{yc:.1f}" r="1.65" fill="#C45764" />'
            )
            for j in range(12):
                x = 27.0 + j * 8.85
                parts.append(
                    f'<rect x="{x:.2f}" y="{yc - 2.6:.1f}" width="6.4" height="5.2" rx="1.0" fill="#B8C9D6" stroke="none" />'
                )
        parts.append(
            '<path d="M27 65 v3 h103.8 v-3" fill="none" stroke="#8FA5B8" stroke-width="1.0" stroke-linecap="round" stroke-linejoin="round" />'
        )
        _replace_children(bench, "\n".join(parts))

    # 3. Replace top-right Docking icon with a minimalist notched circle + fitting triangle.
    ta = root.find(f".//{SVG}g[@id='target-adaptation']")
    if ta is not None:
        for child in ta.findall(SVG + "g"):
            if child.get("transform") == "translate(54 263) scale(0.54)":
                child.set("transform", "translate(54 261)")
                _replace_children(child, """
                    <path d="M-3,0 L10.8,-8.0 A16,16 0 1,0 10.8,8.0 Z" fill="#DCE7F3" stroke="#4574A3" stroke-width="1.5" stroke-linejoin="round" />
                    <path d="M-12.5,-6.5 A12,12 0 0,0 -12.5,6.5" fill="none" stroke="#9BB9D3" stroke-width="1.05" stroke-linecap="round" />
                    <polygon points="3.2,0 19.4,-9.3 19.4,9.3" fill="#FFF0F2" stroke="#C45764" stroke-width="1.5" stroke-linejoin="round" />
                    <path d="M1.2,0 L-1.6,0" fill="none" stroke="#6D9E6C" stroke-width="1.2" stroke-linecap="round" />
                """)
                break

    # 4. Replace Panel E Pose search icon with a notched circle + fitting triangle + pose sampling.
    pose = root.find(f".//{SVG}g[@data-illustration='orientation-search']")
    if pose is not None:
        pose.set("transform", "translate(291 108)")
        _replace_children(pose, """
            <path d="M-9,2 L13.5,-11.0 A26,26 0 1,0 13.5,15.0 Z" fill="#DCE7F3" stroke="#4574A3" stroke-width="1.75" stroke-linejoin="round" />
            <path d="M-25,-8.5 A19.5,19.5 0 0,0 -25,12.5" fill="none" stroke="#9BB9D3" stroke-width="1.25" stroke-linecap="round" />
            <g transform="translate(26 -20) rotate(-26) scale(0.80)">
                <polygon points="-12,0 9,-11.5 9,11.5" fill="none" stroke="#9BAAB7" stroke-width="1.15" stroke-dasharray="2.8 2.1" stroke-linejoin="round" />
            </g>
            <g transform="translate(27 22) rotate(26) scale(0.80)">
                <polygon points="-12,0 9,-11.5 9,11.5" fill="none" stroke="#A7B5C0" stroke-width="1.1" stroke-dasharray="2.6 2.2" stroke-linejoin="round" />
            </g>
            <polygon points="-1.5,2 23.0,-12.0 23.0,16.0" fill="#FFF0F2" stroke="#C45764" stroke-width="1.75" stroke-linejoin="round" />
            <path d="M-6.2,2 L-3.2,2" fill="none" stroke="#6D9E6C" stroke-width="1.4" stroke-linecap="round" />
            <path d="M8,-27 Q23,-30 30,-17" fill="none" stroke="#5C6366" stroke-width="1.2" stroke-linecap="round" />
            <polygon points="31.5,-13.2 26.8,-17.8 31.8,-19.2" fill="#5C6366" />
        """)

    # 5. Replace Panel E Pocket contacts icon with the real cartoon-style PyMOL single-ligand render.
    contacts = root.find(f".//{SVG}g[@data-illustration='schematic-pocket-contact-network']")
    if contacts is not None:
        uri_e = _png_data_uri("fig1_pocket_contact.png")
        _replace_children(contacts, f"""
            <image x="-69" y="-38" width="138" height="82" preserveAspectRatio="xMidYMid meet" xlink:href="{uri_e}" href="{uri_e}" />
        """)

    # 6. Replace Panel F motif-to-contact with a crisp 100% vector Motif -> Interaction -> Hotspot attribution card.
    motif = root.find(f".//{SVG}g[@id='motif-to-contact']")
    if motif is not None:
        _replace_children(motif, """
            <!-- Row 1: Aromatic bicyclic motif -> pi-pi -> PARP1 · Tyr907 (100%) -->
            <rect x="803" y="74" width="66" height="25" rx="4.5" fill="#FFF8F8" stroke="#E2B6BC" stroke-width="0.95" />
            <g transform="translate(818 86.5)">
                <polygon points="0,-3.8 6.8,-7.4 13.6,-3.8 13.6,3.8 6.8,7.4 0,3.8" fill="#FFFFFF" stroke="#C45764" stroke-width="1.35" stroke-linejoin="round" />
                <path d="M2.4,-2.4 L6.8,-4.9 M11.2,-2.4 L11.2,2.4 M2.4,2.4 L6.8,4.9" fill="none" stroke="#C45764" stroke-width="0.72" stroke-linecap="round" />
                <polygon points="13.6,-3.8 21.4,-6.2 26.2,0 21.4,6.2 13.6,3.8" fill="#FFFFFF" stroke="#C45764" stroke-width="1.3" stroke-linejoin="round" />
                <path d="M26.2,0 L34.0,0" fill="none" stroke="#8C959C" stroke-width="1.15" stroke-linecap="round" />
            </g>
            <path d="M871 86.5 L923 86.5" fill="none" stroke="#C45764" stroke-width="1.15" stroke-linecap="round" />
            <polygon points="927,86.5 922.2,88.8 922.2,84.2" fill="#C45764" />
            <rect x="881" y="78.8" width="32" height="15.4" rx="7.7" fill="#FFFFFF" stroke="#E2B6BC" stroke-width="0.8" />
            <text x="897" y="90.0" font-family="Arial" font-size="10.9" font-weight="700" fill="#C45764" text-anchor="middle">π–π</text>
            <text x="932" y="84.0" font-family="Arial" font-size="10.9" font-weight="700" fill="#252829" text-anchor="start">PARP1 · Tyr907</text>
            <rect x="932" y="89.2" width="126" height="6.2" rx="3.1" fill="#EEF3F6" stroke="none" />
            <rect x="932" y="89.2" width="126" height="6.2" rx="3.1" fill="#C45764" stroke="none" />

            <!-- Row 2: Compact aryl-linker motif -> Hyd. -> JAK2 · Leu983 (100%) -->
            <rect x="803" y="106" width="66" height="25" rx="4.5" fill="#F4F8FB" stroke="#BDD1E3" stroke-width="0.95" />
            <g transform="translate(815 118.5)">
                <polygon points="0,0 4.8,-6.6 13.0,-6.6 17.8,0 13.0,6.6 4.8,6.6" fill="#FFFFFF" stroke="#4574A3" stroke-width="1.35" stroke-linejoin="round" />
                <path d="M2.8,0 L6.1,-4.5 M11.7,-4.5 L15.0,0 M6.1,4.5 L11.7,4.5" fill="none" stroke="#4574A3" stroke-width="0.72" stroke-linecap="round" />
                <path d="M17.8,0 L24.5,0 L29.5,-4.8 L35.8,-1.5 M29.5,-4.8 L30.8,3.6" fill="none" stroke="#4574A3" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round" />
                <path d="M35.8,-1.5 L41.0,-4.2" fill="none" stroke="#8C959C" stroke-width="1.1" stroke-linecap="round" />
            </g>
            <path d="M871 118.5 L923 118.5" fill="none" stroke="#4574A3" stroke-width="1.15" stroke-linecap="round" />
            <polygon points="927,118.5 922.2,120.8 922.2,116.2" fill="#4574A3" />
            <rect x="881" y="110.8" width="32" height="15.4" rx="7.7" fill="#FFFFFF" stroke="#BDD1E3" stroke-width="0.8" />
            <text x="897" y="122.0" font-family="Arial" font-size="10.9" font-weight="700" fill="#4574A3" text-anchor="middle">Hyd.</text>
            <text x="932" y="116.0" font-family="Arial" font-size="10.9" font-weight="700" fill="#252829" text-anchor="start">JAK2 · Leu983</text>
            <rect x="932" y="121.2" width="126" height="6.2" rx="3.1" fill="#EEF3F6" stroke="none" />
            <rect x="932" y="121.2" width="126" height="6.2" rx="3.1" fill="#4574A3" stroke="none" />

            <!-- Row 3: Polar heterocycle-amide motif -> HB -> FA7 · His57 (67%) -->
            <rect x="803" y="138" width="66" height="25" rx="4.5" fill="#FCFBF6" stroke="#DFD5AE" stroke-width="0.95" />
            <g transform="translate(816 151.0)">
                <polygon points="0,0.5 6.0,-6.2 14.2,-2.2 12.6,6.4 3.4,6.8" fill="#FFFFFF" stroke="#A09344" stroke-width="1.35" stroke-linejoin="round" />
                <path d="M14.2,-2.2 L22.5,-2.2 28.5,3.0 L36.0,0.5" fill="none" stroke="#A09344" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round" />
                <path d="M21.4,-2.2 L21.4,-8.2 M23.6,-2.2 L23.6,-8.2" fill="none" stroke="#C45764" stroke-width="0.95" stroke-linecap="round" />
                <circle cx="22.5" cy="-9.2" r="2.1" fill="#C45764" />
                <circle cx="6.0" cy="-6.2" r="2.0" fill="#4574A3" />
            </g>
            <path d="M871 150.5 L923 150.5" fill="none" stroke="#A09344" stroke-width="1.15" stroke-linecap="round" />
            <polygon points="927,150.5 922.2,152.8 922.2,148.2" fill="#A09344" />
            <rect x="881" y="142.8" width="32" height="15.4" rx="7.7" fill="#FFFFFF" stroke="#DFD5AE" stroke-width="0.8" />
            <text x="897" y="154.0" font-family="Arial" font-size="10.9" font-weight="700" fill="#8C7E32" text-anchor="middle">HB</text>
            <text x="932" y="148.0" font-family="Arial" font-size="10.9" font-weight="700" fill="#252829" text-anchor="start">FA7 · His57</text>
            <rect x="932" y="153.2" width="126" height="6.2" rx="3.1" fill="#EEF3F6" stroke="none" />
            <rect x="932" y="153.2" width="84.4" height="6.2" rx="3.1" fill="#A09344" stroke="none" />
        """)

    # Position Panel b subscripts explicitly because MuPDF ignores baseline-shift.
    for parent in list(root.iter()):
        for i in range(len(parent) - 1, -1, -1):
            token = parent[i]
            if token.tag != SVG + "text" or token.text != "t" or len(token) != 1:
                continue
            if token[0].tag != SVG + "tspan" or token[0].get("baseline-shift") != "sub":
                continue
            cx, cy = float(token.attrib["x"]), float(token.attrib["y"])
            token.attrib.update({"x": f"{cx - 0.8:.1f}", "text-anchor": "end", "font-size": "13.562", "font-weight": "700"})
            digit = ET.Element(SVG + "text", token.attrib)
            digit.attrib.update({"x": f"{cx - 0.2:.1f}", "y": f"{cy + 2.8:.1f}", "text-anchor": "start", "font-size": "11.0"})
            digit.text, digit.tail, token.tail = token[0].text, token.tail, None
            del token[0]
            parent.insert(i + 1, digit)

    for panel_id, fill, stroke, ink, caption in (
        ("panel-C", "#ECF2F8", "#B7CFE3", "#305A83", "Fluid search (vs. coupled λ = 1)"),
        ("panel-D", "#FBEFF1", "#E2B6BC", "#A54451", "Exact gate deferred to leaf"),
    ):
        panel = root.find(f".//{SVG}g[@id='{panel_id}']")
        if panel is not None:
            panel.extend(_svg_children(f"""
                <rect x="322" y="12.5" width="198" height="21" rx="10.5"
                      fill="{fill}" stroke="{stroke}" stroke-width="0.9" />
                <text class="mechanism-badge" x="421" y="26.6" text-anchor="middle"
                      font-family="Arial" font-size="11.1" font-weight="700" fill="{ink}">{caption}</text>
            """))


def text_runs(node):
    """Yield the editable text and tail fields in SVG reading order."""
    if node.text:
        yield node, "text"
    for child in node:
        if child.tag in (SVG + "tspan", SVG + "textPath", SVG + "a"):
            yield from text_runs(child)
        if child.tail:
            yield child, "tail"


def sync_label(node, seen):
    runs = list(text_runs(node))
    parts = [getattr(element, field) for element, field in runs]
    original = "".join(parts)

    def replace(match):
        phrase = " ".join(match[0].split())
        seen.add(phrase)
        return LABELS[phrase]

    revised = LABEL.sub(replace, original)
    if revised == original:
        return

    # Keep unchanged characters in their original styled/positioned tspans.
    owners = [i for i, part in enumerate(parts) for _ in part]
    updated = [""] * len(parts)
    for op, a, b, c, d in SequenceMatcher(None, original, revised, autojunk=False).get_opcodes():
        if op == "equal":
            for owner, char in zip(owners[a:b], revised[c:d]):
                updated[owner] += char
        elif c < d:
            updated[owners[min(a, len(owners) - 1)]] += revised[c:d]
    for (element, field), value in zip(runs, updated):
        setattr(element, field, value)


def make_label_room(root):
    """Give the 5 pt atom labels and bracketed tokens clearance inside their insets."""
    mini_molecules = []
    fragments = f".//{SVG}g[@id='fragment-representation']/{SVG}g"
    for old, new in (
        ("translate(269 76) scale(0.55)", "translate(232 74) scale(0.78)"),
        ("translate(339 77) scale(0.545)", "translate(307 74) scale(0.78)"),
        ("translate(427 78.8) scale(0.56)", "translate(410 75.5) scale(0.78)"),
    ):
        for sample in root.findall(f"{fragments}[@transform='{old}']"):
            sample.set("transform", new)
            mini_molecules.append(sample)
    for parent in root.findall(f"{fragments}[@transform='translate(138 110) scale(1.04)']"):
        parent.set("transform", "translate(138 106) scale(1.04)")
    for port in root.findall(f"{fragments}/{SVG}circle[@r='8.6']"):
        port.set("r", "9.6")
    tokens = f".//{SVG}g[@id='autoregressive-pretraining']/{SVG}rect[@width='39'][@height='17']"
    for box in root.findall(tokens):
        if box.get("x") in ("108", "237"):
            box.attrib.update(x=str(int(box.get("x")) - 2), width="43")

    panel = f".//{SVG}g[@id='panel-C']"
    stack = "translate(43 392) scale(0.7) translate(-320 -439)"
    for card in root.findall(f"{panel}/{SVG}g[@transform='{stack}']"):
        card.set("transform", "translate(21 386)")
        for i, sheet in enumerate(card.findall(SVG + "rect")):
            sheet.attrib.update(x=str(6 - 3 * i), y=str(3 * i), width="134", height="54")
        for molecule in card.findall(f"{SVG}g[@transform='translate(327 456) scale(0.27)']"):
            molecule.set("transform", "translate(10 13.6) scale(0.55)")
            mini_molecules.append(molecule)
            # Leave the wedge and hashes intact by moving their labels outwards.
            for atom in molecule.findall(SVG + "text"):
                if atom.text == "H":
                    atom.set("x", "-0.5")
                elif atom.text == "OH":
                    atom.attrib.update(x="28.5", y=str(float(atom.get("y")) - 3.7))
        for arrow in root.findall(f"{panel}/{SVG}path[@d='M106 412 L192 412']"):
            arrow.set("d", "M166 412 L192 412")
        for caption in root.findall(f"{panel}/{SVG}text[@y='457']"):
            caption.set("y", "461")
            if caption.text == "Compact elites":
                caption.set("x", "88")

    # Keep about 12 units between each label and its nearest feedback icon.
    for label in root.findall(f".//{SVG}g[@id='panel-E']/{SVG}text"):
        if label.text == "Tree & prefixes":
            label.attrib.update({"x": "117", "y": "206", "text-anchor": "end"})
        elif label.text == "Diversity memory & log":
            label.set("x", "754")
    return mini_molecules


def expand_panel_a_layout(root):
    """Expand vertical breathing room across Panel A tiers to fill lower whitespace and extend its right divider."""
    fr = root.find(f".//{SVG}g[@id='fragment-representation']")
    if fr is not None:
        children = list(fr)
        tiers = [
            (7, 14, 14),    # Parent molecule + BRICS cuts + branch arrows
            (14, 19, 34),   # Three paired-port fragments + bracket + arrow
            (19, 80, 54),   # Two traversal orders token rows + brace + caption
            (80, len(children), 78),  # Down arrow + reassembled molecule + checkmark + bottom caption
        ]
        # Remove tier children from fr and wrap each tier in a translated <g>.
        tier_groups = []
        for start, end, dy in tiers:
            grp = ET.Element(SVG + "g", {"transform": f"translate(0 {dy})"})
            for ch in children[start:end]:
                fr.remove(ch)
                grp.append(ch)
            tier_groups.append(grp)
        for grp in tier_groups:
            fr.append(grp)

    # Keep the Panel A -> Panel B sequence connector aligned with the shifted token rows (371 + 54 = 425).
    enc = root.find(f".//{SVG}g[@id='encoding-to-tokens']")
    if enc is not None:
        for path in enc.findall(SVG + "path"):
            if path.get("d", "").startswith("M532 371"):
                path.set("d", "M532 425 H540 Q547 425 547 433 V479 Q547 487 555 487 H562")

    # Extend Panel A's right vertical divider down to meet the Panel C horizontal divider (skipping connector crossing).
    grid = root.find(f".//{SVG}g[@id='editorial-grid']")
    if grid is not None:
        for path in grid.findall(SVG + "path"):
            if path.get("d", "").startswith("M430 82"):
                path.set("d", "M430 82 V376 M430 448 V540")


def apply_type_floor(node, pt_per_unit):
    """All text transforms in the source are translations and nested uniform scales."""
    for scale in re.findall(r"\bscale\(([^)]+)\)", node.get("transform", "")):
        pt_per_unit *= abs(float(re.split(r"[\s,]+", scale.strip())[-1]))
    units = re.fullmatch(r"(\d+(?:\.\d+)?)(?:px)?", node.get("font-size", ""))
    if units and node.tag in (SVG + "text", SVG + "tspan"):
        size = float(units[1])
        if 0 < size * pt_per_unit < 5:
            new = 5.01 / pt_per_unit  # Allow for rounding in the PDF text matrix.
            node.set("font-size", f"{new:.3f}")
            if "y" in node.attrib:
                node.set("y", f"{float(node.get('y')) + 0.35 * (new - size):.3f}")
            if node.text == "HO":  # Keep the oxygen end next to its bond.
                node.set("x", f"{float(node.get('x')) - 0.75 * (new - size):.3f}")
    for child in node:
        apply_type_floor(child, pt_per_unit)


def polish_mini_molecule_labels(molecules):
    """Clear the final Arial bold glyphs in the corpus and Compact elites insets."""
    for molecule in molecules:
        for atom in molecule.findall(SVG + "text"):
            if atom.text not in ("N", "O", "H", "HO", "OH"):
                continue
            size = float(atom.get("font-size"))
            cx = float(atom.get("x"))
            cy = float(atom.get("y")) - 0.34 * size
            # Half the Arial advance plus padding. All atom anchors are centered.
            half_width = sum(0.39 if ch == "O" else 0.36 for ch in atom.text) * size
            pad = 0.045 * size
            box = ET.Element(SVG + "rect", {
                "x": f"{cx - half_width - pad:.3f}", "y": f"{cy - 0.44 * size:.3f}",
                "width": f"{2 * (half_width + pad):.3f}", "height": f"{0.84 * size:.3f}",
                "fill": "#FFFFFF", "stroke": "none",
            })
            molecule.insert(list(molecule).index(atom), box)

            # Leave extra vertical clearance at the square corners of N and H.
            radius_x = half_width + 0.14 * size
            radius_y = (0.57 if atom.text in ("N", "H") else 0.52) * size
            for line in molecule.findall(SVG + "line"):
                cap = float(line.get("stroke-width")) / 2
                rx, ry = radius_x + cap, radius_y + cap
                for end, other in (("1", "2"), ("2", "1")):
                    x, y = float(line.get("x" + end)), float(line.get("y" + end))
                    # Normalize the clearance ellipse to a unit circle, then
                    # solve for the exit along the original bond (including inner lines).
                    u, v = (x - cx) / rx, (y - cy) / ry
                    c = u*u + v*v - 1
                    if c >= 0:
                        continue
                    dx = float(line.get("x" + other)) - x
                    dy = float(line.get("y" + other)) - y
                    du, dv = dx / rx, dy / ry
                    a, b = du*du + dv*dv, u*du + v*dv
                    if a + 2*b + c <= 0:
                        raise ValueError(f"Bond entirely inside {atom.text} clearance")
                    t = (sqrt(b*b - a*c) - b) / a
                    line.set("x" + end, f"{x + t * dx:.4f}")
                    line.set("y" + end, f"{y + t * dy:.4f}")


def style_svg(source, palette_name="S1_B1_coral_cobalt"):
    colors = svg_colors(palette_name)
    parser = ET.iterparse(source, events=("start-ns",))
    for _, (prefix, uri) in parser:
        if prefix and not re.fullmatch(r"ns\d+", prefix):
            ET.register_namespace(prefix, uri)
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    root = parser.root
    root.attrib.setdefault("viewBox", "0 0 1120 1440")
    root.set("width", f"{PAGE_MM[0]:g}mm")
    root.set("height", f"{PAGE_MM[1]:.9f}mm")
    # One unit of white bleed covers the fractional last scanline at 600 dpi.
    for paper in root.findall(f"{SVG}rect[@x='0'][@y='55'][@width='1120'][@height='1440']"):
        if paper.get("fill", "").upper() == "#FFFFFF":
            paper.attrib.update(x="-1", y="54", width="1122", height="1442")

    grid = root.find(f".//{SVG}g[@id='editorial-grid']")
    if grid is None:
        raise ValueError("Missing editorial-grid group")
    for node in grid.iter():
        for rect in node.findall(SVG + "rect"):
            width = re.fullmatch(r"(\d+(?:\.\d+)?)(?:px)?", rect.get("width", "").strip())
            if width and float(width[1]) >= 1100:
                node.remove(rect)
        if node.tag in (SVG + "path", SVG + "line"):
            node.attrib.update({"stroke": "#D4E0E9", "stroke-width": "1.05"})

    refine_workflow_graphics(root)

    seen = set()
    for node in root.iter():
        if colors:
            for attr in ("fill", "stroke", "stop-color", "style"):
                if attr in node.attrib:
                    node.set(attr, PAINT.sub(lambda m: colors.get(m[0].upper(), m[0]), node.get(attr)))
        if node.tag == SVG + "text":
            size = node.get("font-size")
            if size in TITLE_SIZES:
                node.attrib.update({"font-size": TITLE_SIZES[size], "font-weight": "700"})
                if node.text in ("A", "B", "C", "D", "E", "F"):
                    node.text = node.text.lower()
            elif size == "9" and "".join(node.itertext()).strip() == "1":
                node.set("font-size", "11.2")
            sync_label(node, seen)
    missing = LABELS.keys() - seen
    if missing:
        raise ValueError("Missing manuscript text: " + ", ".join(sorted(missing)))
    mini_molecules = make_label_room(root)
    expand_panel_a_layout(root)
    _, _, width, height = map(float, re.split(r"[\s,]+", root.get("viewBox").strip()))
    apply_type_floor(root, min(PAGE_MM[0] / width, PAGE_MM[1] / height) * 72 / 25.4)
    polish_mini_molecule_labels(mini_molecules)
    return ET.ElementTree(root)


def check_png(path):
    from PIL import Image

    def dpi_ok(image):
        return all(abs(value - DPI) < 0.013 for value in image.info.get("dpi", (0, 0)))

    revised = path.with_suffix(".dpi.png")
    with Image.open(path) as image:
        if image.size == (PIXELS[0], PIXELS[1] - 1):
            # Some renderers round the height down. Add one white row without resampling.
            padded = Image.new("RGB", PIXELS, "white")
            padded.paste(image, mask=image.getchannel("A") if "A" in image.getbands() else None)
            padded.save(revised, dpi=(DPI, DPI))
        elif image.size != PIXELS:
            raise ValueError(f"Expected {PIXELS} px, got {image.size} px")
        elif not dpi_ok(image):
            image.save(revised, dpi=(DPI, DPI))
    if revised.exists():
        revised.replace(path)
    with Image.open(path) as image:
        if image.size != PIXELS or not dpi_ok(image):
            raise ValueError("PNG dimensions or density failed verification")
        return image.size


def render(svg):
    converter = shutil.which("rsvg-convert")
    pdf, png = svg.with_suffix(".pdf"), svg.with_suffix(".png")
    if not converter:
        import pymupdf

        with pymupdf.open(str(svg)) as doc:
            pdf.write_bytes(doc.convert_to_pdf())
            pix = doc[0].get_pixmap(dpi=DPI, alpha=False)
            pix.save(str(png))
        with pymupdf.open(str(pdf)) as rendered:
            box = rendered[0].mediabox
            w_mm, h_mm = box.width * 25.4 / 72, box.height * 25.4 / 72
        if abs(w_mm - PAGE_MM[0]) > 0.25 or abs(h_mm - PAGE_MM[1]) > 0.25:
            raise ValueError(f"Unexpected PDF MediaBox dimensions {(w_mm, h_mm)} mm")
    else:
        subprocess.run([converter, "-f", "pdf", "-d", "72", "-p", "72", "-o", pdf, svg], check=True)
        subprocess.run([converter, "-f", "png", "-d", str(DPI), "-p", str(DPI),
                        "-w", str(PIXELS[0]), "-o", png, svg], check=True)
        raw = pdf.read_bytes()
        # Cairo may store its page dictionary inside a Flate-compressed PDF object stream.
        objects = [raw]
        for header in re.finditer(rb"/Type\s*/ObjStm\b[^>]*?/FlateDecode\b[^>]*>>\s*stream\r?\n", raw):
            objects.append(zlib.decompress(raw[header.end():]))
        dictionaries = b"\n".join(objects)
        media_box = re.search(rb"/MediaBox\s*\[([^]]+)\]", dictionaries)
        if not media_box:
            raise ValueError("Missing PDF MediaBox")
        x0, y0, x1, y1 = map(float, media_box[1].split())
        w_mm = (x1 - x0) * 25.4 / 72
        h_mm = (y1 - y0) * 25.4 / 72
        if abs(w_mm - PAGE_MM[0]) > 0.15 or abs(h_mm - PAGE_MM[1]) > 0.15:
            raise ValueError(f"Unexpected PDF MediaBox dimensions {(w_mm, h_mm)} mm")
        if b"/FontFile" not in dictionaries:
            raise ValueError("Rendered PDF has no embedded fonts")
    width, height = check_png(png)
    return f"PNG {width} x {height} px at {DPI} dpi | PDF MediaBox {w_mm:.1f} x {h_mm:.1f} mm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-svg", type=Path, help="Override the selected palette's source SVG")
    parser.add_argument("--palette", choices=PALETTE_NAMES, default="S1_B1_coral_cobalt")
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures")))
    parser.add_argument("--skip-render", action="store_true", help="Write only the styled SVG")
    args = parser.parse_args()
    try:
        source = args.input_svg or Path(NATIVE_SVGS.get(args.palette, "Pyxis_workflow_180mm.svg"))
        tree = style_svg(source, args.palette)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out_dir) as work:
            svg = Path(work) / f"{NAME}.svg"
            tree.write(svg, encoding="utf-8", xml_declaration=True)
            status = "SVG only" if args.skip_render else render(svg)
            for output in Path(work).iterdir():
                output.replace(args.out_dir / output.name)
    except (OSError, ValueError, ImportError, ET.ParseError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"FIG1_PYXIS_STYLE_OK | {status}")


if __name__ == "__main__":
    main()
