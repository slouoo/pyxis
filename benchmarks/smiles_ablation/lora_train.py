"""Attention-only SMILES policy training with the supplied Pyxis morl package."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Iterator
import numpy as np
import torch
from rdkit import RDLogger

if __package__:
    from . import docking_oracle as oracle, model as net
    from .tokenizer import SmilesTokenizer
else:
    import docking_oracle as oracle
    import model as net
    from tokenizer import SmilesTokenizer


@dataclass
class Trajectory:
    tokens: list[int]
    old_logprobs: list[float]
    reference_logprobs: list[float]
    smiles: str | None
    termination: str
    policy_version: int
    prefix_length: int = 1
    source: str = "direct_policy"


class SmilesPolicy:
    def __init__(self, model: net.SmilesGPT, tokenizer: SmilesTokenizer):
        self.model = model.float().eval()
        self.tokenizer = tokenizer
        self.version = 0
        self.device = model.tok_emb.weight.device

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    @contextmanager
    def reference(self) -> Iterator[None]:
        flags = [
            (m, m.enabled)
            for m in self.model.modules()
            if isinstance(m, net.LoRALinear)
        ]
        try:
            for layer, _ in flags:
                layer.enabled = False
            yield
        finally:
            for layer, enabled in flags:
                layer.enabled = enabled

    def _batch_logprobs(self, ids: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        logits = self.model(ids[:, :-1]).float()
        logits[:, :, 0] = -torch.inf
        return logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)

    def logprobs(self, tokens: list[int], prefix_length: int = 1) -> torch.Tensor:
        ids = torch.tensor([tokens], device=self.device)
        return self._batch_logprobs(ids)[0, prefix_length - 1 :]

    @torch.no_grad()
    def sample_group(self, group_size: int, max_new_tokens: int) -> list[Trajectory]:
        rows = self.model.generate_batch(
            [[1]] * group_size, max_new_tokens, temperature=1.0
        )
        old = self._batch_logprobs(rows).tolist()
        with self.reference():
            ref = self._batch_logprobs(rows).tolist()
        result = []
        for ids, a, b in zip(rows.tolist(), old, ref):
            eos = 2 in ids
            n = ids.index(2) if eos else len(ids) - 1
            tokens = ids[: n + 1]
            smiles = (
                self.tokenizer.decode(tokens)
                if eos and not {1, 3}.intersection(tokens[1:])
                else None
            )
            result.append(
                Trajectory(
                    tokens,
                    a[:n],
                    b[:n],
                    smiles,
                    "eos" if eos else "token_limit",
                    self.version,
                )
            )
        return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    for name in ("base-ckpt", "tokenizer", "docking-dir", "meta-dir", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--target", choices=oracle.BENCHMARK5_BOXES, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--docking-workers", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=192)
    return p


def load_policy(args: argparse.Namespace) -> SmilesPolicy:
    RDLogger.DisableLog("rdApp.*")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = SmilesTokenizer.load(args.tokenizer)
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    model = net.SmilesGPT(net.SmilesGPTConfig(**ckpt["config"]))
    if ckpt.get("vocab", tok.vocab) != tok.vocab or model.config.vocab_size != len(tok):
        raise ValueError("Tokenizer does not match checkpoint")
    if not 0 < args.max_new_tokens < model.config.max_seq_length:
        raise ValueError("Invalid continuation length")
    model.load_state_dict(ckpt["model"])
    model.to(args.device).float().eval()
    net.inject_lora(
        model, target_modules=("query", "key", "value", "proj"), rank=8, alpha=16
    )
    return SmilesPolicy(model, tok)


def main() -> None:
    p = parser()
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--hv-switch", type=int, default=384)
    p.add_argument("--group-size", type=int, default=8)
    args = p.parse_args()
    if min(args.groups, args.group_size) < 1 or args.hv_switch < 0:
        p.error("Invalid group settings")
    sys.path.insert(0, str(args.meta_dir.resolve()))
    from pyxis.model.morl.hypervolume import HypervolumeGuide
    from pyxis.model.morl.pareto import advantages
    from pyxis.model.morl.optimization import update_group

    policy = load_policy(args)
    optimizer = torch.optim.AdamW(
        policy.trainable_parameters(), lr=2e-4, weight_decay=0.01
    )
    guide = HypervolumeGuide(
        oracle.WEIGHTS,
        reference=[0, 0, 0],
        ema_decay=0.9,
        gain_scale=0.001,
        contract=dict(target=args.target, seed=args.seed),
    )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "scores.jsonl"
    if scores.exists() or (out / "COMPLETED.json").exists():
        raise FileExistsError("Use a fresh training output directory")
    with (
        (out / "metrics.jsonl").open("x", encoding="utf8") as log,
        oracle.BatchDockingOracle(
            args.target,
            args.docking_dir,
            args.meta_dir,
            args.docking_workers,
            log_path=scores,
        ) as scorer,
    ):
        for i in range(args.groups):
            trajectories = policy.sample_group(args.group_size, args.max_new_tokens)
            records = scorer.score_batch([t.smiles for t in trajectories])
            stage = "hypervolume" if i < args.hv_switch else "pareto"
            batch = guide.prepare(records)
            adv = (
                batch.advantages
                if stage == "hypervolume"
                else advantages(records, oracle.WEIGHTS, stage)
            )
            apply = max(abs(float(a)) for a in adv) >= 1e-8
            metrics = (
                update_group(
                    policy, optimizer, trajectories, adv, clip_epsilon=0.2, kl_beta=0.02
                )
                if apply
                else {"skipped": "zero group advantage"}
            )
            guide.commit(batch)
            summary = dict(
                target=args.target,
                seed=args.seed,
                group=i + 1,
                actual_updates=policy.version,
                oracle=scorer.stats,
            )
            print(
                json.dumps(
                    dict(
                        **summary,
                        stage=stage,
                        metrics=metrics,
                        hv=batch.diagnostics,
                        optimizer_update_applied=apply,
                    ),
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
    torch.save(net.lora_state_dict(policy.model), out / "adapter_final.pt")
    for name in ("summary.json", "COMPLETED.json"):
        (out / name).write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
