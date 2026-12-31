"""Run the private copy of GEAM's SAC loop against the shared, budgeted oracle."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from benchmarks.baselines.extra_pool import DockingRun


def run_native(sac_type, args, vocab, env):
    config = json.loads(Path(os.environ["BENCHMARK5_SAC_CONFIG"]).read_text())
    arm = config["arm"]
    runtime = Path(config["runtime"])
    with DockingRun(Path(config["output"]), arm, args.target, args.seed, args.num_mols,
                    config["workers"], Path(sys.executable), runtime) as pool:
        if pool.completed:
            return
        import dgl
        import gym
        import rdkit
        import torch_geometric
        from openbabel import openbabel

        cuda = torch.cuda.is_available()
        graph = dgl.graph(([0], [1])).to(args.device)
        if not cuda or graph.device != args.device:
            raise RuntimeError(f"CUDA graph probe failed on {args.device}")
        versions = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                        dgl=dgl.__version__, pyg=torch_geometric.__version__, rdkit=rdkit.__version__,
                        openbabel=openbabel.OBReleaseVersion(), gym=gym.__version__)
        gpu = torch.cuda.get_device_name(args.device)
        print(f"CUDA available={cuda} DGL graph={graph.device} GPU={gpu} {versions}", flush=True)
        updates = vocab_updates = 0
        first_update = None

        class MeasuredSAC(sac_type):
            def update(self, data):
                nonlocal updates, first_update
                if updates == 0:
                    parameter = self.pi_params[0]
                    previous = parameter.detach().clone()
                    if not parameter.is_cuda or not data["rew"].is_cuda:
                        raise RuntimeError("SAC actor or replay minibatch is on CPU")
                    torch.cuda.synchronize(args.device)
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    before = time.perf_counter()
                    timestamp = datetime.now(timezone.utc).isoformat()
                    start_event.record()
                    super().update(data)
                    end_event.record()
                    torch.cuda.synchronize(args.device)
                    duration = time.perf_counter() - before
                    delta = (parameter.detach() - previous).abs().max().item()
                    if not np.isfinite(delta) or delta == 0:
                        raise RuntimeError("The first SAC update did not change a finite actor weight")
                    first_update = dict(step=self.t, utc=timestamp, wall_s=duration,
                                        cuda_event_ms=start_event.elapsed_time(end_event),
                                        seconds_into_sac_run=before - started, pool_size=len(pool.rows),
                                        actor_max_abs_change=delta, device=str(parameter.device))
                    print("FIRST_SAC_UPDATE " + json.dumps(first_update), flush=True)
                else:
                    super().update(data)
                updates += 1

            def update_vocab(self, mol_list, scores_list):
                nonlocal vocab_updates
                super().update_vocab(mol_list, scores_list)
                vocab_updates += 1

        agent = MeasuredSAC(args, vocab, env)
        env.benchmark_count = lambda: len(pool.rows)

        def reward_batch():
            split = len(env.smile_list) - len(agent.ga_smiles_list)
            rows = pool.score(env.smile_list[:split], "sac", agent.t)
            rows += pool.score(env.smile_list[split:], "graph_ga", agent.t)
            def component(key):
                return np.array([r[key] if r["status"] == "ok" else 0.0 for r in rows])
            return (component("activity"), component("qed"), component("sa_desirability")), component("search_reward")

        env.reward_batch_vqs = reward_batch
        started = time.perf_counter()
        agent.run()
        if config["require_update"] and not updates:
            raise RuntimeError("The requested smoke pool finished before its first scheduled SAC update")
        pool.finish(implementation=config["implementation"], versions=versions, gpu=gpu,
                    cuda_available=cuda, dgl_graph_device=str(graph.device),
                    sac_updates=updates, first_sac_update=first_update, vocab_updates=vocab_updates,
                    initial_vocab_size=config["vocab_size"], final_vocab_size=len(vocab["FRAG"]),
                    vocab_sha256=config["vocab_sha256"], vocab_source=config["vocab_source"],
                    fgib_sha256=(hashlib.sha256(Path(args.gib_path).read_bytes()).hexdigest() if arm == "geam" else None),
                    ga_reproduction=(arm == "geam"), fgib_vocab_updates_enabled=(arm == "geam"),
                    start_steps=args.start_steps, update_after=args.update_after, update_every=args.update_every,
                    batch_size=args.batch_size, env_steps=agent.t, slurm_job=os.getenv("SLURM_JOB_ID"),
                    raw_csv=str(Path(agent.fname).resolve()))
