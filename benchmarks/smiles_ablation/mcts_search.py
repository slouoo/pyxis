"""Lockstep SMILES tree search for Benchmark5."""

from __future__ import annotations
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import Any
import torch
from rdkit.Chem.Scaffolds import MurckoScaffold

if __package__:
    from . import docking_oracle as oracle, lora_train as training, model as net
else:
    import docking_oracle as oracle
    import lora_train as training
    import model as net

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from time import monotonic

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
    includeChirality=True,
    useBondTypes=True,
    countSimulation=False,
)


def featurize_smiles_2057(
    smiles: str | None,
    sa_score,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Exact 2057-dim R1 feature contract: 2048 Morgan (r=2, chiral) + 9 RDKit descriptors."""
    if not smiles or not isinstance(smiles, str):
        return {
            "status": "invalid",
            "canonical": None,
            "qed": None,
            "sa_raw": None,
        }, None
    mol = Chem.MolFromSmiles(smiles)
    if (
        mol is None
        or mol.GetNumAtoms() == 0
        or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    ):
        return {
            "status": "invalid",
            "canonical": None,
            "qed": None,
            "sa_raw": None,
        }, None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    p = QED.properties(mol)
    q = float(QED.qed(mol, qedProperties=p))
    sa = float(sa_score(mol))
    props = np.asarray(
        [p.MW, p.ALOGP, p.HBA, p.HBD, p.PSA, p.ROTB, p.AROM, q, sa], dtype=np.float64
    )
    if not np.isfinite(props).all():
        return {
            "status": "invalid",
            "canonical": None,
            "qed": None,
            "sa_raw": None,
        }, None
    bits = np.zeros(2048, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_MORGAN.GetFingerprint(mol), bits)
    x = np.empty(2057, dtype=np.float32)
    x[:2048] = bits
    x[2048:] = props
    return {
        "status": "ok",
        "canonical": canonical,
        "qed": q,
        "sa_raw": sa,
        "mw": float(p.MW),
    }, x


class TransformedExtraTreesSurrogate:
    def __init__(self, seed, sa_score):
        self.sa_score = sa_score
        params = dict(
            n_estimators=128,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.3,
            random_state=seed,
            n_jobs=4,
        )
        self.regressor = ExtraTreesRegressor(**params)
        self.classifier = ExtraTreesClassifier(class_weight="balanced", **params)

    def fit(self, path):
        history = {}
        features = []
        with path.open(encoding="utf8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("status") != "ok":
                    continue
                md, x = featurize_smiles_2057(row["smiles"], self.sa_score)
                s = md["canonical"]
                ds = float(row["docking_affinity"])
                if x is None or s in history or not math.isfinite(ds):
                    continue
                history[s] = dict(md, smiles=s, docking_affinity=ds)
                features.append(x)
        if not features:
            raise ValueError("No usable LoRA scores")
        X = np.stack(features)
        y = np.array([r["docking_affinity"] for r in history.values()])
        self.regressor.fit(X, y)
        self.classifier.fit(X, y <= np.percentile(y, 5))
        return list(history.values())

    def predict_batch(self, smiles_list):
        rows, features, valid = [], [], []
        for s in smiles_list:
            try:
                row, x = featurize_smiles_2057(s, self.sa_score)
            except (ValueError, RuntimeError, OverflowError):
                row, x = (
                    dict(status="invalid", canonical=None, qed=None, sa_raw=None),
                    None,
                )
            row.setdefault("mw", None)
            row["predicted_docking_affinity"] = None
            rows.append(row)
            if x is not None:
                valid.append(row)
                features.append(x)
        if valid:
            X = np.stack(features)
            q10 = np.quantile(
                [t.predict(X) for t in self.regressor.estimators_], 0.1, axis=0
            )
            classes = list(self.classifier.classes_)
            p_top5 = (
                self.classifier.predict_proba(X)[:, classes.index(1)]
                if 1 in classes
                else np.zeros(len(X))
            )
            for row, ds in zip(valid, q10 - 1.8 * p_top5):
                row["predicted_docking_affinity"] = float(ds)
        return rows


_DIVERSITY = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def delayed_mcts_utility(
    activity: float,
    qed: float,
    sa_raw: float,
    mw: float,
    cur_step: int,
    prefix_ha: int,
    is_terminal: bool = False,
    early_penalty_floor: float = 0.05,
) -> float:
    dock = min(1.0, max(0.0, activity / 15))
    progress = min(1.0, max(0.0, (cur_step - 2) / 2))
    if prefix_ha > 0:
        progress = min(progress, max(0.0, (prefix_ha - 12) / 6))
    lam = (
        1.0
        if is_terminal
        else early_penalty_floor + (1 - early_penalty_floor) * progress
    )
    penalty = min(0.35, 0.0045 * max(0.0, mw - 370))
    if qed > 0.5 and sa_raw < 5:
        full = (
            0.6 * dock
            + 0.32 * min(1.0, max(0.0, qed))
            + 0.08 * min(1.0, max(0.0, (10 - sa_raw) / 9))
        )
        full += 0.22 * (qed > 0.7 and sa_raw < 3)
        full -= 0.28 * (max(0.0, (0.7 - qed) / 0.7) + max(0.0, (sa_raw - 3) / 7))
    else:
        full = -0.05 - 0.5 * (max(0.0, (0.5 - qed) / 0.5) + max(0.0, (sa_raw - 5) / 5))
    return (1 - lam) * dock + lam * (full - penalty)


def tier(row: dict) -> int:
    if row["qed"] > 0.7 and row["sa_raw"] < 3:
        return 1
    return 2 if row["qed"] > 0.5 and row["sa_raw"] < 5 else 3


def archive(rows: list[dict], tok: training.SmilesTokenizer) -> list[list[int]]:
    prefixes = []
    for row in sorted(
        rows,
        key=lambda r: r["docking_affinity"] - 1.8 * (tier(r) == 1 and r["mw"] <= 380),
    ):
        if row["mw"] > 380:
            continue
        try:
            ids = tok.encode(row["smiles"], add_eos=False)
        except ValueError:
            continue
        prefix = ids[: min(max(6, len(ids) // 2), 16)]
        if len(prefix) > 1 and 3 not in prefix and prefix not in prefixes:
            prefixes.append(prefix)
            if len(prefixes) == 12:
                break
    return prefixes


def complete(model, prefixes, max_new_tokens):
    """Group by prefix length so each row gets its full continuation budget."""
    groups = {}
    for i, prefix in enumerate(prefixes):
        groups.setdefault(len(prefix), []).append(i)
    result = [None] * len(prefixes)
    for length, indices in groups.items():
        budget = min(max_new_tokens, model.config.max_seq_length - length)
        batch = model.generate_batch(
            [prefixes[i] for i in indices], max_new_tokens=budget, temperature=1.0
        )
        for i, ids in zip(indices, batch.tolist()):
            result[i] = ids[: ids.index(2) + 1] if 2 in ids else ids
    return result


@dataclass(eq=False)
class Node:
    ids: list[int]
    children: list[Node] = field(default_factory=list)
    visits: int = 0
    total: float = 0.0
    exhausted: bool = False

    def select(self, depth: int, limit: int) -> list[Node]:
        path = [self]
        while (
            len(path) <= depth and len(path[-1].ids) < limit and path[-1].ids[-1] != 2
        ):
            node = path[-1]
            if not node.children:
                break
            c = (0.1, 0.2, 0.4, 0.6)[min(len(path) - 1, 3)]

            def puct(child: Node) -> float:
                if not child.visits:
                    return math.inf
                return child.total / child.visits + c * math.sqrt(node.visits) / (
                    len(node.children) * (1 + child.visits)
                )

            live = [x for x in node.children if not x.exhausted]
            if not live:
                break
            path.append(max(live, key=puct))
            if path[-1].visits == 0:
                break
        return path


def expand(paths: list[list[Node]], model: net.SmilesGPT, args) -> None:
    limit = model.config.max_seq_length
    groups = {}
    for path in paths:
        node = path[-1]
        if (
            len(path) <= args.max_split_depth
            and node.ids[-1] != 2
            and len(node.ids) < limit
            and (node.visits or len(path) == 1)
        ):
            groups.setdefault(len(node.ids), []).append(path)
    for group in groups.values():
        rows = complete(
            model,
            [path[-1].ids for path in group for _ in range(4)],
            args.chunk_tokens,
        )
        for i, path in enumerate(group):
            node = path[-1]
            for ids in rows[i * 4 : i * 4 + 4]:
                if not any(c.ids == ids for c in node.children):
                    node.children.append(Node(ids))
            path.append(node.children[0])


def heavy_atoms(ids: list[int], tok: training.SmilesTokenizer) -> int:
    # Unclosed rings and branches make partial SMILES unsuitable for sanitization.
    return sum(
        bool(
            re.match(r"^(?:[A-Za-z]|\[\d*(?!\d)(?!H(?![a-z]))[a-zA-Z])", tok.tokens[i])
        )
        for i in ids[1:]
        if i >= 4
    )


def propose(
    paths: list[list[Node]],
    policy: training.SmilesPolicy,
    surrogate: TransformedExtraTreesSurrogate,
    recent: list,
    cache: dict,
    args,
    counts: dict,
) -> list[dict | None]:
    k = args.proposal_count
    live = [p[-1].ids for p in paths if p[-1].ids[-1] != 2 for _ in range(k)]
    samples = iter(complete(policy.model, live, args.max_new_tokens))
    pools = []
    features = {}
    for path in paths:
        prefix = path[-1].ids
        pool = {}
        terminal = prefix[-1] == 2
        for _ in range(1 if terminal else k):
            ids = prefix if terminal else next(samples)
            counts["total"] += 1
            if ids[-1] != 2 or 1 in ids[1:] or 3 in ids:
                continue
            s = oracle.canonical_valid_smiles(policy.tokenizer.decode(ids))
            if not s:
                continue
            counts["valid"] += 1
            features.setdefault(s, None)
            pool[s] = None
        pools.append(pool)
    for s, row in zip(features, surrogate.predict_batch(list(features))):
        if row["status"] != "ok":
            continue
        fp = _DIVERSITY.GetFingerprint(Chem.MolFromSmiles(s))
        bonus = 0.03 * (
            1 - max(DataStructs.BulkTanimotoSimilarity(fp, recent), default=0.0)
        )
        row.update(smiles=s, fp=fp, bonus=bonus)
        features[s] = row
    chosen = []
    reserved = set()
    for path, pool in zip(paths, pools):
        candidates = [
            features[s]
            for s in pool
            if features[s] and s not in cache and s not in reserved
        ]
        if not candidates:
            chosen.append(None)
            continue
        gated = args.arm == "sm_gated"
        coupled = args.arm == "sm_coupled"
        if gated:
            best = min(map(tier, candidates))
            candidates = [r for r in candidates if tier(r) == best]
        ha = heavy_atoms(path[-1].ids, policy.tokenizer)

        def score(r: dict) -> float:
            activity = -r["predicted_docking_affinity"]
            if gated and tier(r) <= 2:
                value = min(1.0, max(0.0, activity / 15))
                if tier(r) == 2:
                    value = (
                        0.60 * value
                        + 0.32 * r["qed"]
                        + 0.08 * min(1.0, max(0.0, (10 - r["sa_raw"]) / 9))
                    )
            else:
                value = delayed_mcts_utility(
                    activity,
                    r["qed"],
                    r["sa_raw"],
                    r["mw"],
                    len(path) - 1,
                    ha,
                    is_terminal=coupled or gated,
                    early_penalty_floor=1.0 if coupled else 0.05,
                )
            return value + r["bonus"]

        selected = (
            random.choice(candidates)
            if random.random() < 0.15
            else max(candidates, key=score)
        )
        chosen.append(selected)
        reserved.add(selected["smiles"])
    return chosen


def summarize(rows: list[dict], counts: dict, target: str) -> dict:
    ds = np.asarray([r["docking_affinity"] for r in rows])
    tiers = np.asarray([tier(r) for r in rows])
    hits = ds < oracle.BENCHMARK5_ACTIVE_MEDIANS[target]
    strict = tiers == 1
    top = np.sort(ds[strict])[: math.ceil(0.05 * len(rows))]
    scaffolds = set()
    for row, hit in zip(rows, hits & strict):
        if hit:
            scaffold = MurckoScaffold.GetScaffoldForMol(
                Chem.MolFromSmiles(row["smiles"])
            )
            if scaffold.GetNumAtoms():
                scaffolds.add(
                    Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
                )
    return dict(
        target=target,
        n=len(rows),
        active_median_ds=oracle.BENCHMARK5_ACTIVE_MEDIANS[target],
        strict_hit_ratio_pct=float(100 * (hits & strict).mean()),
        standard_hit_ratio_pct=float(100 * (hits & (tiers <= 2)).mean()),
        ds_top5pct_strict_qual=float(top.mean()) if top.size else None,
        strict_retention_pct=100.0
        * int((hits & strict).sum())
        / max(1, int((hits & (tiers <= 2)).sum())),
        rollout_total=counts["total"],
        rollout_valid=counts["valid"],
        strict_scaffolds=len(scaffolds),
        affinity_hit_pct=float(100 * hits.mean()),
        strict_feas_pct=float(100 * strict.mean()),
        rollout_validity_pct=100 * counts["valid"] / counts["total"],
        rollouts=counts,
        ds_mean=float(ds.mean()),
        qed_mean=float(np.mean([r["qed"] for r in rows])),
        sa_mean=float(np.mean([r["sa_raw"] for r in rows])),
        mw_mean=float(np.mean([r["mw"] for r in rows])),
    )


def search(
    args, policy: training.SmilesPolicy, scorer: oracle.BatchDockingOracle, scores
) -> dict:
    surrogate = TransformedExtraTreesSurrogate(args.seed, scorer.sa.calculateScore)
    initial = surrogate.fit(args.lora_scores)
    rows = []
    counts = dict(total=0, valid=0)
    recent = []
    limit = policy.model.config.max_seq_length
    static = archive(initial, policy.tokenizer)
    prefixes = static
    tree_id = 0

    def spawn():
        nonlocal tree_id
        cold = tree_id % 4 == 0
        tree_id += 1
        return Node([1] if cold or not prefixes else random.choice(prefixes))

    trees = [spawn() for _ in range(args.concurrent_trees)]
    stall = 0
    while len(rows) < args.success_target:
        before = len(rows)
        batch = min(len(trees), args.success_target - before, 600 - before % 600)
        paths = [tree.select(args.max_split_depth, limit) for tree in trees[:batch]]
        expand(paths, policy.model, args)
        picks = propose(paths, policy, surrogate, recent, scorer.cache, args, counts)
        records = iter(scorer.score_batch([r["smiles"] for r in picks if r]))
        for path, pick in zip(paths, picks):
            result = next(records) if pick else None
            success = result and result["status"] == "ok"
            if pick:
                recent.append(pick["fp"])
                del recent[:-256]
            if success:
                result["mw"] = pick["mw"]
                rows.append(result)
                fields = (
                    "smiles",
                    "status",
                    "docking_affinity",
                    "activity",
                    "qed",
                    "sa_raw",
                    "sa_desirability",
                    "success_index",
                )
                print(
                    json.dumps({k: result[k] for k in fields}, allow_nan=False),
                    file=scores,
                    flush=True,
                )
            leaf = path[-1]
            leaf.exhausted = (
                leaf.ids[-1] == 2
                or len(leaf.ids) >= limit
                or (not pick and leaf.visits >= 3)
            )
            for depth in reversed(range(len(path))):
                node = path[depth]
                reward = -2.0
                if success:
                    reward = delayed_mcts_utility(
                        result["activity"],
                        result["qed"],
                        result["sa_raw"],
                        result["mw"],
                        depth,
                        heavy_atoms(node.ids, policy.tokenizer),
                        is_terminal=node.ids[-1] == 2,
                        early_penalty_floor=1.0 if args.arm == "sm_coupled" else 0.05,
                    )
                node.visits += 1
                node.total += reward
                if node.children:
                    node.exhausted = all(child.exhausted for child in node.children)
        stall = stall + 1 if len(rows) == before else 0
        if stall >= 100:
            raise RuntimeError(
                f"No new successful docking in 100 rounds: {scorer.stats}"
            )
        if len(rows) > before and len(rows) % 600 == 0:
            prefixes = archive(rows, policy.tokenizer) or static
        for i, tree in enumerate(trees):
            if tree.exhausted or tree.visits >= 40:
                trees[i] = spawn()
    return dict(
        **summarize(rows, counts, args.target),
        seed=args.seed,
        arm=args.arm,
        oracle=scorer.stats,
    )


def main() -> None:
    p = training.parser()
    p.add_argument("--adapter-ckpt", type=Path, required=True)
    p.add_argument("--lora-scores", type=Path, required=True)
    p.add_argument(
        "--arm", choices=("sm_wo_gate", "sm_gated", "sm_coupled"), required=True
    )
    defaults = dict(
        success_target=3000,
        concurrent_trees=8,
        chunk_tokens=6,
        max_split_depth=8,
        proposal_count=12,
    )
    for key, value in defaults.items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    args = p.parse_args()
    if min(vars(args)[key] for key in defaults) < 1:
        p.error("Search sizes must be positive")
    started = monotonic()
    policy = training.load_policy(args)
    net.load_lora_state_dict(
        policy.model,
        torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True),
    )
    policy.model.eval()
    out = args.output_dir / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "scores.jsonl"
    if scores.exists():
        raise FileExistsError(scores)
    with (
        scores.open("x", encoding="utf8") as stream,
        oracle.BatchDockingOracle(
            args.target,
            args.docking_dir,
            args.meta_dir,
            workers=args.docking_workers,
        ) as scorer,
    ):
        summary = search(args, policy, scorer, stream)
    summary["elapsed_sec"] = monotonic() - started
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
