"""Nondominated ranking and exact 3D hypervolume, for maximization."""
import numpy as np

def ranks(points):
    values = np.asarray(points, dtype=float)
    if len(values) == 0:
        return np.array([], dtype=int)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Pareto inputs must be a finite matrix")
    remaining = list(range(len(values)))
    result = np.empty(len(values), dtype=int)
    level = 0
    while remaining:
        front = []
        subset = values[remaining]
        for i in remaining:
            dominated = np.any(np.all(subset >= values[i], axis=1) & np.any(subset > values[i], axis=1))
            if not dominated:
                front.append(i)
        result[front] = level
        removed = set(front)
        remaining = [i for i in remaining if i not in removed]
        level += 1
    return result

def advantages(records, weights, method="pareto"):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    scores = np.zeros(len(records), dtype=float)
    good = [i for i, record in enumerate(records) if record["status"] == "ok"]
    if good:
        points = np.asarray([records[i]["objectives"] for i in good])
        if method == "weighted":
            scores[good] = 1.0 + points @ w
        elif method == "pareto":
            levels = ranks(points)
            # The bounded tie-break cannot reverse nondomination layers.
            scores[good] = 2.0 + levels.max() - levels + 0.25 * (points @ w)
        else:
            raise ValueError("Unknown advantage method: " + method)
    std = scores.std()
    return (scores - scores.mean()) / max(std, 1e-8)

def hypervolume(points):
    p = np.asarray(points, dtype=float)
    if len(p) == 0:
        return 0.0
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite normalized three-objective vectors")
    p = p[np.all(p > 0, axis=1)]
    if len(p) == 0:
        return 0.0
    p = p[ranks(p) == 0]
    def volume(q):
        if len(q) == 0:
            return 0.0
        if q.shape[1] == 1:
            return float(q[:, 0].max())
        bounds = np.concatenate(([0.0], np.unique(q[:, 0])))
        return sum((right-left) * volume(q[q[:, 0] >= right, 1:])
                   for left, right in zip(bounds[:-1], bounds[1:]))
    return float(volume(p))

def summarize(records):
    good = [r for r in records if r["status"] == "ok"]
    points = [r["objectives"] for r in good]
    front = [good[i] for i, rank in enumerate(ranks(points)) if rank == 0]
    return {"unique_records": len(records), "successfully_scored": len(good),
            "pareto_size": len(front), "hypervolume_reference": [0.0, 0.0, 0.0],
            "hypervolume": hypervolume(points), "pareto_smiles": [r["smiles"] for r in front]}
