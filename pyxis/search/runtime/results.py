"""KG1 generation checkpoints at naturally drained search boundaries."""
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from .common import need, sha


def publish(path, chunks):
    """Publish a complete file without replacing an existing result."""
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            for chunk in chunks:
                temp.write(chunk)
                digest.update(chunk)
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            temp.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        try:
            # Windows rename refuses an existing destination. On POSIX a hard link
            # gives the same exclusive publication while rename would replace it.
            if os.name == "nt":
                os.rename(temp_path, path)
            else:
                os.link(temp_path, path)
            created = True
        except FileExistsError:
            created = False
        return created, digest.hexdigest()
    finally:
        temp_path.unlink(missing_ok=True)


def read_checkpoint(marker, scores, job, cutoff):
    saved = json.loads(marker.read_text(encoding="utf-8"))
    for key, expected in (("cutoff", cutoff), ("target", job["target"]), ("seed", job["seed"]),
                          ("model_source_seed", job["model_source_seed"]),
                          ("source_policy_version", job["policy_version"])):
        need(saved[key] == expected, f"Checkpoint {key} mismatch")
    need(saved["score_inventory"]["sha256"] == sha(scores), "Checkpoint success list changed")
    return saved


def capture(job, cutoff):
    out = Path(job["run"]) / "checkpoints" / str(cutoff)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "STATISTICS.json"
    scores = out / "successful_scores.jsonl"
    if marker.exists():
        return read_checkpoint(marker, scores, job, cutoff)

    # Hold a single read-only SQLite snapshot across the count, ordered rows and tree states.
    uri = Path(job["db"]).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN")
        snapshot = dict(db.execute("SELECT * FROM stats").fetchone())
        need(snapshot["docking_successes"] == cutoff and snapshot["inflight"] == 0
             and job["active"] == 0, "Checkpoint natural idle boundary")
        records = db.execute(
            "SELECT key,record,success_index FROM scores WHERE success_index IS NOT NULL "
            "AND success_index<=? ORDER BY success_index", (cutoff,),
        ).fetchall()
        rows = [json.loads(record["record"]) for record in records]
        need(len(rows) == cutoff and [record["success_index"] for record in records]
             == list(range(1, cutoff + 1)), "First-success order")
        need(len({row["smiles"] for row in rows}) == cutoff
             and all(row["status"] == "ok" and math.isfinite(row["docking_affinity"]) for row in rows),
             "Successful pool")
        trees = db.execute("SELECT state,detail FROM tree_states").fetchall()
        db.execute("COMMIT")
    finally:
        db.close()

    encoded = ((json.dumps(row, allow_nan=False) + "\n").encode("utf-8") for row in rows)
    created, score_sha = publish(scores, encoded)
    if not created:
        need(sha(scores) == score_sha, "An existing success list differs from the database snapshot")
    completed = [json.loads(tree["detail"]) for tree in trees if tree["state"] == "completed"]
    payload = {
        "checkpoint_scope": "generation_only", "created_unix": time.time(),
        "target": job["target"], "seed": job["seed"], "model_source_seed": job["model_source_seed"],
        "source_policy_version": job["policy_version"], "cutoff": cutoff,
        "metrics": {"successful_candidates": cutoff}, "oracle_snapshot": snapshot,
        "active_trees": 0, "pending": 0, "nested_prefix_not_independent_run": True,
        "score_inventory": {"path": str(scores), "sha256": score_sha},
        "completed_tree_depths": [tree.get("max_depth", 0) for tree in completed],
        "completed_tree_visits": [tree.get("root_visits", 0) for tree in completed],
        "cost_note": "Cumulative same pool at this boundary; never sum checkpoint costs",
        "teacher_model_used": False,
    }
    meta = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    created, _ = publish(marker, [meta])
    return payload if created else read_checkpoint(marker, scores, job, cutoff)
