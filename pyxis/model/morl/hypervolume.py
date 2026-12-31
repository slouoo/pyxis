"""Paper-inspired hypervolume reward modulation for molecular outcome archives.

Equations (5)-(6): EMA smoothing and 0.5 + 1.5*tanh(smoothed_gain).
Adaptation: all candidates in a group are scored against the SAME old molecular
archive, and receive individual coefficients. The EMA history is shared from
the previous group; it is committed once, using the mean valid candidate gain.
This is not the paper's held-out policy-performance archive.
"""
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .pareto import hypervolume, ranks, advantages

def normalized_points(points):
    p = np.asarray(points, dtype=float)
    if p.size == 0:
        return np.empty((0, 3), dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite three-objective vectors")
    if np.any(p < 0) or np.any(p > 1):
        raise ValueError("Objectives must use the fixed [0,1] normalization")
    return p

def nondominated(points):
    p = normalized_points(points)
    if len(p) == 0:
        return p
    p = np.unique(p, axis=0)
    return p[ranks(p) == 0]

def contract_digest(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()

def resolve_stage(method, step, hv_steps):
    if method == "hv_pareto":
        return "hypervolume" if step < hv_steps else "pareto"
    if method not in ("hypervolume", "pareto", "weighted"):
        raise ValueError("Unknown training method: " + method)
    return method

@dataclass
class GuidanceBatch:
    advantages: np.ndarray
    rewards: np.ndarray
    diagnostics: dict
    next_archive: np.ndarray
    next_ema: float
    revision: int

class HypervolumeGuide:
    def __init__(self, weights, reference=(0,0,0), ema_decay=0.9,
                 gain_scale=1.0, contract=None):
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != (3,) or not np.isfinite(self.weights).all() or np.any(self.weights < 0) or self.weights.sum() <= 0:
            raise ValueError("Three finite nonnegative objective weights are required")
        self.weights = self.weights / self.weights.sum()
        self.reference = np.asarray(reference, dtype=float)
        if self.reference.shape != (3,) or not np.isfinite(self.reference).all() or np.any(self.reference > 0):
            raise ValueError("Reference must be finite and no greater than the normalized lower bound 0")
        if not np.isfinite(ema_decay) or not 0 <= ema_decay < 1:
            raise ValueError("ema_decay must be in [0,1)")
        if not np.isfinite(gain_scale) or gain_scale <= 0:
            raise ValueError("gain_scale must be positive")
        self.ema_decay, self.gain_scale = float(ema_decay), float(gain_scale)
        self.contract = copy.deepcopy(contract or {})
        self.archive = np.empty((0,3), dtype=float)
        self.ema_gain = 0.0
        self.revision = 0

    def volume(self, points):
        p = normalized_points(points)
        return hypervolume(p-self.reference) if len(p) else 0.0

    def prepare(self, records):
        """Pure calculation; no archive mutation until commit after policy update."""
        if not records:
            raise ValueError("Empty rollout group")
        valid = [i for i,r in enumerate(records) if r["status"] == "ok"]
        points = normalized_points([records[i]["objectives"] for i in valid])
        before = self.volume(self.archive)
        gains = np.zeros(len(records), dtype=float)
        smooth = np.zeros(len(records), dtype=float)
        coefficients = np.zeros(len(records), dtype=float)
        rewards = np.zeros(len(records), dtype=float)
        for i,point in zip(valid, points):
            gains[i] = max(0.0, self.volume(np.vstack((self.archive,point)))-before)
            smooth[i] = self.ema_decay*self.ema_gain + (1-self.ema_decay)*gains[i]
            coefficients[i] = 0.5 + 1.5*np.tanh(smooth[i]/self.gain_scale)
            # +1 is a molecular feasibility offset, not part of paper Eq. (6).
            # Invalid / failed evaluations stay at zero and never enter the archive.
            rewards[i] = 1.0 + coefficients[i]*float(point @ self.weights)
        next_archive = nondominated(np.vstack((self.archive,points)))
        after = self.volume(next_archive)
        next_ema = (self.ema_decay*self.ema_gain + (1-self.ema_decay)*float(gains[valid].mean())
                    if valid else self.ema_gain)
        std = rewards.std()
        adv = (rewards-rewards.mean())/max(float(std),1e-8)
        baseline = advantages(records, self.weights, method="weighted")
        diagnostics = {
            "archive_revision_before": self.revision,
            "archive_size_before": len(self.archive), "archive_size_after": len(next_archive),
            "hypervolume_before": before, "hypervolume_after": after,
            "group_union_gain": max(0.0,after-before),
            "ema_gain_before": self.ema_gain, "ema_gain_after": next_ema,
            "individual_gains": gains.tolist(), "smoothed_gains": smooth.tolist(),
            "reward_coefficients": coefficients.tolist(), "adjusted_rewards": rewards.tolist(),
            "advantages": adv.tolist(), "weighted_baseline_advantages": baseline.tolist(),
            "advantage_delta_l2": float(np.linalg.norm(adv-baseline)),
            "gain_positive_count": int(np.sum(gains>1e-12)),
            "gain_reference": "frozen_pre_group_molecular_archive",
        }
        return GuidanceBatch(adv,rewards,diagnostics,next_archive,next_ema,self.revision)

    def commit(self, batch):
        if batch.revision != self.revision:
            raise ValueError("Stale or already committed hypervolume batch")
        self.archive = batch.next_archive.copy()
        self.ema_gain = float(batch.next_ema)
        self.revision += 1

    def state_dict(self):
        return {"schema_version":1, "archive_kind":"molecular_outcomes",
                "weights":self.weights.tolist(), "reference":self.reference.tolist(),
                "ema_decay":self.ema_decay, "gain_scale":self.gain_scale,
                "contract":self.contract, "contract_sha256":contract_digest(self.contract),
                "points":self.archive.tolist(),"ema_gain":self.ema_gain,"revision":self.revision,
                "hypervolume":self.volume(self.archive)}

    def load_state_dict(self, data):
        if data.get("schema_version")!=1 or data.get("archive_kind")!="molecular_outcomes":
            raise ValueError("Unsupported archive schema")
        if data.get("contract_sha256")!=contract_digest(self.contract) or data.get("contract")!=self.contract:
            raise ValueError("Archive scoring contract / base checkpoint mismatch")
        for name in ("weights","reference","ema_decay","gain_scale"):
            if not np.array_equal(np.asarray(data[name]),np.asarray(getattr(self,name))):
                raise ValueError("Archive configuration mismatch: "+name)
        p = normalized_points(data["points"])
        cleaned = nondominated(p)
        if len(cleaned)!=len(p):
            raise ValueError("Archive contains duplicate or dominated points")
        ema = float(data["ema_gain"])
        revision = data["revision"]
        if not np.isfinite(ema) or ema<0 or not isinstance(revision,int) or revision<0:
            raise ValueError("Invalid saved EMA / archive revision")
        if not np.isclose(self.volume(cleaned),data["hypervolume"],rtol=1e-10,atol=1e-12):
            raise ValueError("Stored archive hypervolume is inconsistent")
        self.archive, self.ema_gain, self.revision = cleaned,ema,revision

    def save(self, path, **metadata):
        with Path(path).open("x") as stream:
            json.dump({"guide":self.state_dict(),"metadata":metadata},stream,indent=2,allow_nan=False)

    def load(self,path):
        data=json.loads(Path(path).read_text())
        self.load_state_dict(data["guide"])
        return data.get("metadata",{})
