"""Run AiZynthFinder planning and resume successful routes."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

VERSION = "4.4.0"
BASE = "uspto"
RB = "uspto+ringbreaker"
ROUTES = """smiles stereo_mode policy_key config_key reused_from_isomeric
aizynth_version stock templates filter_policy max_transforms iteration_limit time_limit
run_status attempts is_solved in_stock_root n_steps n_precursors n_precursors_in_stock
pct_precursors_in_stock top_score n_routes search_time_s failure_reason mw n_brics_bonds
n_nonring_single_bonds brics_bond_ratio n_brics_frags brics_frags_in_stock_pct
brics_all_frags_in_stock""".split()
JOIN = "uspto_is_solved uspto_n_steps rb_run_status rb_is_solved rb_n_steps rb_rescued".split()
_DUMMY_RE = re.compile(r"\[\d+\*\]")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("samples-csv", "unique-csv", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--aizynth-config", type=Path, default=Path(
        "./data/pyxis_plugin_validation_20261207/aizynth_config_hz.yml"))
    p.add_argument("--workers", type=int, default=60)
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--time-limit", type=int, default=60)
    p.add_argument("--iteration-limit", type=int, default=100)
    p.add_argument("--max-transforms", type=int, default=6)
    p.add_argument("--ringbreaker-frac", type=float, default=0.10)
    p.add_argument("--rb-salt", default="pyxis_agy_stage02_rb_v1")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if min(args.workers, args.chunk_size) < 1 or args.max_retries < 0:
        p.error("workers and chunk size must be positive and retries nonnegative")
    if not 0 <= args.ringbreaker_frac <= 1:
        p.error("ringbreaker fraction must be in [0, 1]")
    return args


def _brics_features(csmi: str, stock_obj: Any, mol_cls: Any) -> dict[str, Any]:
    from rdkit import Chem
    from rdkit.Chem import BRICS, Descriptors

    m = Chem.MolFromSmiles(csmi)
    if m is None:
        return {
            "mw": None, "n_brics_bonds": 0, "n_nonring_single_bonds": 0,
            "brics_bond_ratio": 0.0, "n_brics_frags": 0, "brics_frags_in_stock_pct": None,
            "brics_all_frags_in_stock": False,
        }
    mw = float(Descriptors.MolWt(m))
    brics_bonds = list(BRICS.FindBRICSBonds(m))
    n_nonring_single = sum(
        1 for b in m.GetBonds()
        if (not b.IsInRing()) and b.GetBondType() == Chem.BondType.SINGLE
    )
    in_stock = 0
    valid_frags = 0
    for fr in BRICS.BRICSDecompose(m):
        fm = None
        try:
            raw_m = Chem.MolFromSmiles(fr)
            if raw_m is not None:
                rw = Chem.RWMol(raw_m)
                for a in rw.GetAtoms():
                    if a.GetAtomicNum() == 0:
                        a.SetAtomicNum(1)
                        a.SetIsotope(0)
                fm = rw.GetMol()
                Chem.SanitizeMol(fm)
                fm = Chem.RemoveHs(fm)
        except Exception:
            fm = None
        if fm is None:
            clean_smi = _DUMMY_RE.sub("", fr).replace("()", "")
            fm = Chem.MolFromSmiles(clean_smi)
        if fm is None or fm.GetNumHeavyAtoms() == 0:
            continue
        valid_frags += 1
        if stock_obj is None:
            continue
        try:
            is_in_stock = mol_cls(rd_mol=fm) in stock_obj
        except Exception:
            try:
                is_in_stock = mol_cls(smiles=Chem.MolToSmiles(fm)) in stock_obj
            except Exception:
                continue
        if is_in_stock:
            in_stock += 1
    return {
        "mw": mw,
        "n_brics_bonds": len(brics_bonds),
        "n_nonring_single_bonds": n_nonring_single,
        "brics_bond_ratio": float(len(brics_bonds) / max(n_nonring_single, 1)),
        "n_brics_frags": valid_frags,
        "brics_frags_in_stock_pct": (100.0 * in_stock / valid_frags) if (valid_frags > 0 and stock_obj is not None) else None,
        "brics_all_frags_in_stock": bool(valid_frags > 0 and in_stock == valid_frags),
    }

def config_key(args, policy):
    return (f"aiz{VERSION}|pol={policy}|flt=uspto|stk=zinc|mt={args.max_transforms}"
            f"|it={args.iteration_limit}|tl={args.time_limit}|thr=1")


def init_worker(args, policy):
    global finder, molecule, options
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    ver = importlib.metadata.version("aizynthfinder")
    if ver != VERSION:
        raise RuntimeError(f"Expected AiZynthFinder {VERSION}, found {ver}")
    from aizynthfinder.aizynthfinder import AiZynthFinder
    from aizynthfinder.chem import Molecule

    molecule, options = Molecule, args
    finder = AiZynthFinder(configfile=str(args.aizynth_config))
    finder.config.search.time_limit = args.time_limit
    finder.config.search.iteration_limit = args.iteration_limit
    finder.config.search.max_transforms = args.max_transforms
    finder.stock.select("zinc")
    finder.expansion_policy.select(policy.split("+"))
    if "uspto" in finder.filter_policy.items:
        finder.filter_policy.select("uspto")


def solve(smiles):
    features = {}
    for attempt in range(1, options.max_retries + 2):
        try:
            if not features:
                features = _brics_features(smiles, finder.stock, molecule)
            start = time.perf_counter()
            finder.target_smiles = smiles
            finder.tree_search()
            finder.build_routes()
            stats = finder.extract_statistics()
            elapsed = time.perf_counter() - start
            total = stats.get("number_of_precursors")
            available = stats.get("number_of_precursors_in_stock")
            pct = 100 * available / total if total and available is not None else None
            return dict(features, smiles=smiles, attempts=attempt, run_status="ok",
                        failure_reason="", is_solved=bool(stats.get("is_solved", False)),
                        in_stock_root=bool(stats.get("in_stock", False)),
                        n_steps=stats.get("number_of_steps"), n_precursors=total,
                        n_precursors_in_stock=available, pct_precursors_in_stock=pct,
                        top_score=stats.get("top_score"), n_routes=stats.get("number_of_routes", 0),
                        search_time_s=elapsed)
        except Exception as exc:
            if attempt == options.max_retries + 1:
                return dict(features, smiles=smiles, attempts=attempt, run_status="crash",
                            failure_reason=repr(exc), is_solved=None)


def solve_chunk(chunk):
    return [solve(s) for s in chunk]


def load_cache(path):
    cache = {}
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue  # interrupted append
                if row["run_status"] == "ok":
                    cache[tuple(row[k] for k in ROUTES[:4])] = row
    return cache


def phase(args, cache, stream, targets, mode, policy, previous=None):
    key = config_key(args, policy)
    meta = dict(stereo_mode=mode, policy_key=policy, config_key=key,
                reused_from_isomeric=False, aizynth_version=VERSION, stock="zinc",
                templates=policy, filter_policy="uspto", max_transforms=args.max_transforms,
                iteration_limit=args.iteration_limit, time_limit=args.time_limit)
    results, pending, reused = {}, [], []
    for s in targets:
        cached = cache.get((s, mode, policy, key))
        source = (previous or {}).get(s)
        if source and source["run_status"] == "ok":
            row = dict(source, stereo_mode=mode, reused_from_isomeric=True)
            if cached != row:
                reused.append(row)
            results[s] = row
        elif cached:
            results[s] = cached
        else:
            pending.append(s)

    def record(rows):
        for row in rows:
            stream.write(json.dumps(row, default=float) + "\n")
            results[row["smiles"]] = row
        stream.flush()
        print(f"{mode}/{policy}: {len(results)}/{len(targets)}", flush=True)

    record(reused)
    size = args.chunk_size
    if pending:
        chunks = [pending[i:i + size] for i in range(0, len(pending), size)]
        with ProcessPoolExecutor(min(args.workers, len(chunks)), initializer=init_worker,
                                 initargs=(args, policy)) as pool:
            futures = [pool.submit(solve_chunk, chunk) for chunk in chunks]
            for future in as_completed(futures):
                record([meta | r for r in future.result()])
    return {s: results[s] for s in targets}


def subset(args, samples, iso):
    groups = defaultdict(list)
    for row in samples:
        s = row["iso_smiles"]
        result = iso[s]
        if row["cohort"] != "calibrated_E" or result["run_status"] != "ok":
            continue
        group = row["host"], row["target"], row["arm"], result["is_solved"]
        token = f"{row['run_id']}|{row['stratum']}|{s}|{args.rb_salt}"
        groups[group].append((hashlib.sha256(token.encode()).digest(), row))
    for key in sorted(groups):
        rows = groups[key]
        rows.sort(key=lambda pair: pair[0])
        n = min(len(rows), max(1, round(args.ringbreaker_frac * len(rows))))
        for _, row in rows[:n]:
            yield row


def join_sample(row, iso, rb):
    s = row["iso_smiles"]
    a, b = iso[s], rb[s]
    return dict(row, uspto_is_solved=a["is_solved"], uspto_n_steps=a.get("n_steps"),
                rb_run_status=b["run_status"], rb_is_solved=b["is_solved"],
                rb_n_steps=b.get("n_steps"),
                rb_rescued=None if b["is_solved"] is None else
                (not a["is_solved"] and b["is_solved"]))


def summarize(routes, joined):
    phases = []
    groups = defaultdict(list)
    for r in routes:
        groups[r["stereo_mode"], r["policy_key"]].append(r)
    for (mode, policy), rows in groups.items():
        ok = [r for r in rows if r["run_status"] == "ok"]
        solved = sum(r["is_solved"] for r in ok)
        phases.append(dict(stereo_mode=mode, policy_key=policy, count=len(rows),
                           ok=len(ok), crashes=len(rows) - len(ok), solved=solved,
                           reused=sum(r["reused_from_isomeric"] for r in rows),
                           solve_rate=solved / len(ok) if ok else None))

    def rescues(rows):
        saved = [r for r in rows if r["rb_rescued"]]
        return dict(sample_rows=len(rows), rescued=len(saved),
                    unique_rescued=len({r["iso_smiles"] for r in saved}))

    pairs = defaultdict(list)
    for r in joined:
        pairs[r["host"], r["arm"]].append(r)
    by_pair = [dict(host=h, arm=a, **rescues(rows)) for (h, a), rows in sorted(pairs.items())]
    return dict(routes=len(routes), phases=phases, ringbreaker=rescues(joined),
                ringbreaker_by_host_arm=by_pair)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def preview(args, cache, samples, targets, stripped):
    def completed(smiles, mode, policy):
        return cache.get((smiles, mode, policy, config_key(args, policy)))

    iso = {s: completed(s, "isomeric", BASE) for s in targets}
    missing = sum(r is None for r in iso.values())
    for s in targets:
        if iso[s] is None:
            iso[s] = dict(run_status="ok", is_solved=False)
    selected = list(subset(args, samples, iso))
    rb = {r["iso_smiles"] for r in selected}
    remaining = set(stripped) - set(targets)
    print(json.dumps(dict(
        samples=len(samples), isomeric=len(targets), isomeric_pending=missing,
        stripped=len(stripped), stripped_reusable=len(stripped) - len(remaining),
        stripped_pending=sum(not completed(s, "stripped", BASE) for s in remaining),
        ringbreaker_rows=len(selected), ringbreaker_unique=len(rb),
        ringbreaker_pending=sum(not completed(s, "isomeric", RB) for s in rb),
        assumption="Estimates assume pending Phase 1 searches finish ok and unsolved."
        if missing else "Phase 1 complete"), indent=2))


def main():
    start = time.perf_counter()
    args = parse_args()
    fields, samples = read_csv(args.samples_csv)
    _, unique = read_csv(args.unique_csv)
    targets = sorted({r["iso_smiles"] for r in unique})
    stripped = sorted({r["stripped_smiles"] for r in unique})
    out = args.out_dir
    path = out / "routes_checkpoint.jsonl"
    cache = load_cache(path)
    if args.dry_run:
        preview(args, cache, samples, targets, stripped)
        return

    out.mkdir(parents=True, exist_ok=True)
    # Keep an interrupted final line separate from the next append.
    if path.exists() and path.stat().st_size:
        with path.open("a+b") as stream:
            stream.seek(-1, os.SEEK_END)
            if stream.read() != b"\n":
                stream.write(b"\n")
    with path.open("a", encoding="utf-8") as stream:
        iso = phase(args, cache, stream, targets, "isomeric", BASE)
        flat = phase(args, cache, stream, stripped, "stripped", BASE, iso)
        selected = list(subset(args, samples, iso))
        rb_targets = sorted({r["iso_smiles"] for r in selected})
        rb = phase(args, cache, stream, rb_targets, "isomeric", RB)

    routes = [*iso.values(), *flat.values(), *rb.values()]
    joined = [join_sample(r, iso, rb) for r in selected]
    write_csv(out / "routes.csv", ROUTES, routes)
    write_csv(out / "ringbreaker_subset.csv", fields + JOIN, joined)
    summary = summarize(routes, joined)
    summary.update(samples=len(samples), elapsed_wall_s=time.perf_counter() - start)
    (out / "aizynth_run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
