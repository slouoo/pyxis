"""Genetic GFN with the authors' PMO SMILES prior, rank replay and Benchmark5 reward."""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from benchmarks.baselines.extra_pool import DockingRun
from benchmarks.baselines.genetic_search import (
    EliteQueue, GraphExpert, arguments, initialize, rank_weights, sha256,
)
from pyxis.config import SERVER_FRAGMENT_MORL

DEFAULT_REPO = (SERVER_FRAGMENT_MORL / "output/benchmark5"
                / "extra6_repos/genetic_gfn")


def trajectory_logp(network, tokens, lengths, go):
    # Only token choices through the first EOS belong to the SMILES trajectory.
    previous = torch.full_like(tokens[:, 0], go)
    hidden = network.init_h(len(tokens))
    logp = tokens.new_zeros(len(tokens), dtype=torch.float32)
    for step in range(tokens.size(1)):
        logits, hidden = network(previous, hidden)
        previous = tokens[:, step]
        chosen = logits.log_softmax(-1).gather(1, previous[:, None]).squeeze(1)
        logp = logp + chosen * (step < lengths)
    return logp


def run_target(args, target):
    with DockingRun(args.output_root, "genetic_gfn", target, args.seed, args.success_target,
                    args.dock_workers, args.oracle_python, args.runtime) as run:
        if run.completed:
            return
        initialize(args.seed)
        src = args.repo.resolve() / "pmo/main/genetic_gfn"
        sys.path.insert(0, str(src))
        from data_structs import Vocabulary
        from model import RNN

        vocab_file, prior_file = src / "data/Voc", src / "data/Prior.ckpt"
        vocab = Vocabulary(init_from_file=str(vocab_file))
        agent = RNN(vocab)
        device = torch.device(args.device)
        weights = torch.load(prior_file, map_location=device, weights_only=True)
        agent.rnn.load_state_dict(weights, strict=True)
        agent.rnn.to(device)
        prior = copy.deepcopy(agent.rnn).eval().requires_grad_(False)
        log_z = torch.nn.Parameter(torch.tensor([5.], device=device))
        optimizer = torch.optim.Adam([{"params": agent.rnn.parameters(), "lr": 5e-4},
                                      {"params": [log_z], "lr": 0.1}])
        replay = EliteQueue(1024)
        expert = GraphExpert(args.geam_source, 0.01)
        encoded, child_keys = {}, set()
        steps = updates = children_in_updates = 0
        last_loss = None
        while run.remaining:
            steps += 1
            with torch.no_grad():
                seqs, _, _ = agent.sample(min(args.batch_size, run.remaining))
            smis = [vocab.decode(seq) for seq in seqs.cpu().numpy()]
            replay.add(run.score(smis, "policy", steps))
            if len(replay.scores) >= args.population_size:
                for _ in range(2):
                    if not run.remaining:
                        break
                    keys = list(replay.scores)
                    weights = rank_weights(len(keys), 0.01)
                    parents = np.random.choice(keys, args.population_size, p=weights / weights.sum())
                    recs = run.score(expert.children(parents, args.offspring_size), "genetic_expert", steps)
                    child_keys.update(r["smiles"] for r in recs if r["status"] == "ok")
                    replay.add(recs)

            for smi in replay.scores:
                if smi not in encoded:
                    try:
                        encoded[smi] = torch.as_tensor(vocab.encode(vocab.tokenize(smi)), dtype=torch.long)
                    except KeyError:
                        encoded[smi] = None  # Still part of the oracle pool.
            keys = [s for s in replay.scores if encoded[s] is not None]
            if len(keys) >= args.replay_size:
                weights = rank_weights(len(keys), 0.01)
                for _ in range(8):
                    draw = np.random.choice(keys, args.replay_size, p=weights / weights.sum())
                    seqs = [encoded[s] for s in draw]
                    tokens = pad_sequence(seqs, batch_first=True, padding_value=vocab.vocab["EOS"]).to(device)
                    lengths = torch.tensor([len(s) for s in seqs], device=device)
                    logp = trajectory_logp(agent.rnn, tokens, lengths, vocab.vocab["GO"])
                    with torch.no_grad():
                        prior_logp = trajectory_logp(prior, tokens, lengths, vocab.vocab["GO"])
                    reward = torch.tensor([replay.scores[s] for s in draw], dtype=logp.dtype, device=device)
                    # The official prior-KL configuration uses log R(x) = beta * oracle(x).
                    loss = (logp + log_z - 50 * reward).square().mean() + 0.01 * (logp - prior_logp).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite trajectory balance loss")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    updates += 1
                    children_in_updates += sum(s in child_keys for s in draw)
                    last_loss = loss.item()
        run.finish(prior=str(prior_file), prior_sha256=sha256(prior_file), vocab_sha256=sha256(vocab_file),
                   graph_ga_sha256=expert.hashes, steps=steps, optimizer_updates=updates,
                   last_loss=last_loss, log_z=log_z.item(), offspring_replay_draws=children_in_updates,
                   device=str(device), policy_batch=args.batch_size, replay_batch=args.replay_size,
                   population_size=args.population_size, offspring_size=args.offspring_size,
                   beta=50, kl_coefficient=0.01, rank_coefficient=0.01, replay_capacity=1024,
                   replay_updates_per_step=8, ga_generations=2, mutation_rate=0.01)


def main():
    parser = arguments(__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-size", type=int, default=64)
    parser.add_argument("--population-size", type=int, default=64)
    parser.add_argument("--offspring-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.replay_size, args.population_size, args.offspring_size) < 1:
        parser.error("Batch, replay, population and offspring sizes must be positive")
    # The official MultiGRU chooses its device using torch.cuda.is_available().
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    for target in args.targets:
        run_target(args, target)


if __name__ == "__main__":
    main()
