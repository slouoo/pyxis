"""Official ChemTSv2 character-GRU MCTS with optional Pyxis leaf selection."""
from __future__ import annotations

import argparse
import math
import pickle
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from benchmarks.baselines.run_graph_ga_plugin import CallBudgetDockingRun, plugin_docking_run
from pyxis.config import ALL_BENCHMARK_TARGETS, SERVER_FRAGMENT_MORL
from pyxis.plugin.leaf_gate_plugin import PluginConfig, PyxisLeafGatePlugin


MAX_LEN = 81


class ChemTSv2GRU(nn.Module):
    """PyTorch execution of the exported, reset-after Keras ChemTSv2 model."""

    def __init__(self, weights_npz: Path, tokens_pkl: Path, device: str = "cpu"):
        super().__init__()
        with Path(tokens_pkl).open("rb") as stream:
            self.tokens = list(pickle.load(stream))
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        if "&" not in self.token_to_id or "\n" not in self.token_to_id:
            raise ValueError("ChemTSv2 vocabulary must contain '&' BOS and newline EOS tokens")
        self.bos_id, self.eos_id = self.token_to_id["&"], self.token_to_id["\n"]

        with np.load(weights_npz, allow_pickle=False) as weights:
            emb_dim = int(weights["emb"].shape[1])
            hidden = int(weights["gru0_recurrent"].shape[0])
            self.embedding = nn.Embedding(len(self.tokens), emb_dim)
            self.gru0 = nn.GRU(emb_dim, hidden, batch_first=True)
            self.gru1 = nn.GRU(hidden, hidden, batch_first=True)
            self.dense = nn.Linear(hidden, len(self.tokens))
            with torch.no_grad():
                self.embedding.weight.copy_(torch.as_tensor(weights["emb"], dtype=torch.float32))
                self._load_gru(self.gru0, weights, "gru0", hidden)
                self._load_gru(self.gru1, weights, "gru1", hidden)
                self.dense.weight.copy_(torch.as_tensor(weights["dense_kernel"].T, dtype=torch.float32))
                self.dense.bias.copy_(torch.as_tensor(weights["dense_bias"], dtype=torch.float32))
        self.to(torch.device(device))
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _reorder(gates: np.ndarray, hidden: int) -> np.ndarray:
        return np.concatenate((gates[..., hidden:2 * hidden], gates[..., :hidden],
                               gates[..., 2 * hidden:]), axis=-1)

    @classmethod
    def _load_gru(cls, layer: nn.GRU, weights, prefix: str, hidden: int) -> None:
        layer.weight_ih_l0.copy_(torch.as_tensor(cls._reorder(weights[f"{prefix}_kernel"], hidden).T,
                                                 dtype=torch.float32))
        layer.weight_hh_l0.copy_(torch.as_tensor(cls._reorder(weights[f"{prefix}_recurrent"], hidden).T,
                                                 dtype=torch.float32))
        bias = weights[f"{prefix}_bias"]
        layer.bias_ih_l0.copy_(torch.as_tensor(cls._reorder(bias[0], hidden), dtype=torch.float32))
        layer.bias_hh_l0.copy_(torch.as_tensor(cls._reorder(bias[1], hidden), dtype=torch.float32))

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def _decode(self, token_ids: list[int]) -> str:
        try:
            start = token_ids.index(self.bos_id) + 1
        except ValueError:
            start = 0
        chars = []
        for token_id in token_ids[start:]:
            if token_id == self.eos_id:
                break
            chars.append(self.tokens[token_id])
        return "".join(chars)

    @torch.no_grad()
    def _prefix_state(self, prefix_token_ids: list[int]):
        if not prefix_token_ids:
            raise ValueError("ChemTSv2 prefix cannot be empty")
        ids = torch.as_tensor(prefix_token_ids, dtype=torch.long, device=self.device).view(1, -1)
        x, h0 = self.gru0(self.embedding(ids))
        x, h1 = self.gru1(x)
        return h0, h1, self.dense(x[:, -1, :])

    @torch.no_grad()
    def sample_completions(self, prefix_token_ids: list[int], n_samples: int, max_len: int = 81,
                           temperature: float = 1.0, generator=None) -> list[str]:
        if n_samples < 1:
            return []
        if max_len < 0 or temperature <= 0:
            raise ValueError("max_len must be nonnegative and temperature must be positive")
        prefix = [int(token_id) for token_id in prefix_token_ids]
        if self.eos_id in prefix:
            return [self._decode(prefix)] * n_samples
        h0, h1, logits = self._prefix_state(prefix)
        h0 = h0.expand(-1, n_samples, -1).contiguous()
        h1 = h1.expand(-1, n_samples, -1).contiguous()
        logits = logits.expand(n_samples, -1)
        done = [False] * n_samples
        generated: list[list[int]] = [[] for _ in range(n_samples)]
        for _ in range(max_len):
            step_logits = logits.clone()
            step_logits[:, self.bos_id] = -torch.inf
            probs = torch.softmax(step_logits / temperature, dim=-1)
            sampled = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            for i, token_id in enumerate(sampled.tolist()):
                if not done[i]:
                    generated[i].append(token_id)
                    done[i] = token_id == self.eos_id
            if all(done):
                break
            x, h0 = self.gru0(self.embedding(sampled).unsqueeze(1), h0)
            x, h1 = self.gru1(x, h1)
            logits = self.dense(x[:, 0, :])
        return [self._decode(prefix + suffix) for suffix in generated]

    @torch.no_grad()
    def next_probs(self, prefix_token_ids: list[int]) -> np.ndarray:
        _, _, logits = self._prefix_state(prefix_token_ids)
        return torch.softmax(logits[0], dim=-1).cpu().numpy()


@dataclass
class MCTSNode:
    token_ids: list[int]
    depth: int
    parent: MCTSNode | None = None
    children: list[MCTSNode] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    virtual_loss: int = 0
    is_terminal: bool = False


def _candidate_token_ids(model: ChemTSv2GRU, node: MCTSNode) -> list[int]:
    probs = model.next_probs(node.token_ids)
    order = np.argsort(-probs, kind="stable")
    selected, cumulative = [], 0.0
    for token_id in order:
        token_id = int(token_id)
        if token_id == model.bos_id:
            continue
        selected.append(token_id)
        cumulative += float(probs[token_id])
        if cumulative >= 0.995 or len(selected) >= 10:
            break
    return selected


def _expand(node: MCTSNode, model: ChemTSv2GRU, max_len: int) -> None:
    if node.is_terminal or node.depth >= max_len:
        node.is_terminal = True
        return
    for token_id in _candidate_token_ids(model, node):
        is_eos = token_id == model.eos_id
        node.children.append(MCTSNode(
            token_ids=node.token_ids + [token_id],
            depth=node.depth + (0 if is_eos else 1),
            parent=node,
            is_terminal=is_eos,
        ))
    if not node.children:
        node.is_terminal = True


def _uct_child(node: MCTSNode, c_val: float, rng: random.Random) -> MCTSNode:
    parent_visits = max(1, node.visits + node.virtual_loss)
    scored = []
    for child in node.children:
        visits = child.visits + child.virtual_loss
        if visits == 0:
            score = math.inf
        else:
            score = child.total_reward / visits + c_val * math.sqrt(
                2.0 * math.log(parent_visits) / visits
            )
        scored.append((score, child))
    best = max(score for score, _ in scored)
    return rng.choice([child for score, child in scored if score == best])


def _select_leaf(root: MCTSNode, model: ChemTSv2GRU, c_val: float, max_len: int,
                 rng: random.Random) -> tuple[MCTSNode, list[MCTSNode]]:
    node, path = root, [root]
    while node.children and not node.is_terminal:
        if node.depth >= max_len:
            node.is_terminal = True
            break
        node = _uct_child(node, c_val, rng)
        path.append(node)
    if node.depth >= max_len:
        node.is_terminal = True
    for item in path:
        item.virtual_loss += 1
    if not node.is_terminal and not node.children:
        _expand(node, model, max_len)
    return node, path


def _release_virtual_loss(path: list[MCTSNode]) -> None:
    for node in path:
        node.virtual_loss = max(0, node.virtual_loss - 1)


def _backpropagate(path: list[MCTSNode], reward: float) -> None:
    for node in path:
        node.virtual_loss = max(0, node.virtual_loss - 1)
        node.visits += 1
        node.total_reward += reward


def _prefix_heavy_atoms(model: ChemTSv2GRU, token_ids: list[int]) -> int:
    smiles = model._decode(token_ids)
    return len(re.findall(r"Cl|Br|[CNOSFPIcnos]", smiles))


def _select_for_leaf(model: ChemTSv2GRU, plugin: PyxisLeafGatePlugin, leaf: MCTSNode,
                     seen: set[str], proposal_k: int, mode: str, temperature: float,
                     generator: torch.Generator):
    prefix_ha = _prefix_heavy_atoms(model, leaf.token_ids)
    leaf_step = max(1, prefix_ha // 4)
    if leaf.is_terminal:
        completions = [model._decode(leaf.token_ids)]
    else:
        count = 1 if mode == "original" else proposal_k
        completions = model.sample_completions(
            leaf.token_ids, count, max_len=max(0, MAX_LEN - leaf.depth),
            temperature=temperature, generator=generator,
        )

    attempts = 8 if mode == "original" and not leaf.is_terminal else 1
    for attempt in range(attempts):
        if attempt:
            completions = model.sample_completions(
                leaf.token_ids, 1, max_len=max(0, MAX_LEN - leaf.depth),
                temperature=temperature, generator=generator,
            )
        selected, _ = plugin.select_candidates(
            completions, k_select=1, cur_step=leaf_step,
            prefix_heavy_atoms=prefix_ha, seen=seen,
        )
        if selected:
            return selected[0], leaf_step, prefix_ha
    return None, leaf_step, prefix_ha


def optimize(args: argparse.Namespace, run: CallBudgetDockingRun, model: ChemTSv2GRU,
             plugin: PyxisLeafGatePlugin) -> None:
    rng = random.Random(args.seed)
    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    root = MCTSNode([model.bos_id], depth=0)
    attempted: set[str] = set()
    iter_idx = no_new_valid = 0
    while run.remaining:
        iter_idx += 1
        batch_leaves = min(args.dock_workers, run.remaining)
        seen_or_queued = set(run.seen) | attempted
        jobs: list[tuple[str, MCTSNode, list[MCTSNode], int, int]] = []
        for _ in range(batch_leaves):
            leaf, path = _select_leaf(root, model, args.c_val, MAX_LEN, rng)
            smiles, leaf_step, prefix_ha = _select_for_leaf(
                model, plugin, leaf, seen_or_queued, args.proposal_k,
                args.mode, args.temperature, generator,
            )
            if smiles is None:
                _release_virtual_loss(path)
                continue
            seen_or_queued.add(smiles)
            attempted.add(smiles)
            jobs.append((smiles, leaf, path, leaf_step, prefix_ha))

        if not jobs:
            no_new_valid += 1
            if no_new_valid >= 3 or (root.children and all(child.is_terminal for child in root.children)):
                root = MCTSNode([model.bos_id], depth=0)
                no_new_valid = 0
            continue

        no_new_valid = 0
        records = run.score([job[0] for job in jobs], stage=f"chemtsv2_{args.mode}", step=iter_idx)
        if len(records) != len(jobs):
            raise RuntimeError("DockingRun returned a different number of records than requested")
        plugin.observe(records)
        for record, (_, leaf, path, leaf_step, prefix_ha) in zip(records, jobs):
            reward = plugin.compute_reward(
                record, cur_step=leaf_step, prefix_heavy_atoms=prefix_ha,
                is_terminal=leaf.is_terminal,
            )
            _backpropagate(path, float(reward))
        print(f"[{run.arm}/{run.target}] iteration {iter_idx}: "
              f"{run.calls}/{run.budget} calls ({len(run.rows)} ok)", flush=True)

    run.finish(method="ChemTSv2_MCTS", plugin_host="chemtsv2", plugin_mode=args.mode,
               plugin_telemetry=plugin.get_telemetry(), weights=str(args.weights_npz))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-npz", type=Path, required=True)
    parser.add_argument("--tokens-pkl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", choices=ALL_BENCHMARK_TARGETS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--dock-workers", type=int, default=14)
    parser.add_argument("--runtime", type=Path, default=SERVER_FRAGMENT_MORL / "runtime")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--mode", choices=("original", "coupled_penalty", "pyxis_plugin"), default="original")
    parser.add_argument("--arm-name")
    parser.add_argument("--proposal-k", type=int)
    parser.add_argument("--c-val", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.proposal_k is None:
        args.proposal_k = 1 if args.mode == "original" else 16
    if min(args.budget, args.dock_workers, args.proposal_k) < 1:
        parser.error("budget, docking workers and proposal-k must be positive")
    if args.temperature <= 0 or args.c_val < 0:
        parser.error("temperature must be positive and c-val must be nonnegative")
    args.arm_name = args.arm_name or f"chemtsv2_{args.mode}"

    with plugin_docking_run(args, "chemtsv2") as run:
        if run.completed:
            return
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model = ChemTSv2GRU(args.weights_npz, args.tokens_pkl, device=args.device)
        plugin = PyxisLeafGatePlugin(PluginConfig(
            mode=args.mode, seed=args.seed, runtime_dir=str(args.runtime),
            suppress_until_step=2, full_penalty_from_step=4,
            suppress_heavy_atoms=12, full_heavy_atoms=16,
        ))
        optimize(args, run, model, plugin)


if __name__ == "__main__":
    main()
