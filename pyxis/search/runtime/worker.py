"""O3 fixed P1 roots and N4 proposals, sibling threshold .8 in both arms; true scorer unchanged."""
import contextlib
import hashlib
import json
import os
import random
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pyxis.model.native_policy import NativePolicy
from pyxis.model.morl.scoring import DockingBudgetExhausted
from .mcts import MCTS, MCTSConfig, MolecularProblemState, MonteCarloTreeSearchNode
from .roots import root_spec as original_root_spec, prove_initial_root
from .shared import SharedScorer, release_failed_owner, connect

BASE = None
REGISTRY = None
REGISTRY_BINDING = None
from .selector import Ledger, ActionLedger, RolloutSelector, canonical_identity, digest, registered_count, ROOT_MODE
ARMS = {"P":"score_visits", "O":"score_visits"}
PREFIX_LIBRARIES = {}


def root_spec(job,tree_id,tokenizer,metadata,rows):
 return original_root_spec(job,tree_id,tokenizer,metadata,rows)


def preload(native):
 global BASE
 torch.set_num_threads(1)
 torch.set_num_interop_threads(1)
 BASE=NativePolicy(base_checkpoint=native['base_checkpoint']['path'],base_sha256=native['base_checkpoint']['sha256'],
  vocab_path=native['vocab']['path'],vocab_sha256=native['vocab']['sha256'],device='cpu',rank=8,alpha=16,
  source_model_path=native['source_model']['path'])


def resource_pairs(cpus,threads=2):
 """Deterministic complete SMT groups contained wholly in registered task CPUs."""
 allowed=set(cpus);pairs=set()
 for cpu in sorted(allowed):
  text=(Path("/sys/devices/system/cpu")/("cpu"+str(cpu))/"topology/thread_siblings_list").read_text().strip()
  siblings=set()
  for part in text.split(","):
   if "-"in part:
    low,high=map(int,part.split("-"));siblings.update(range(low,high+1))
   else:siblings.add(int(part))
  group=tuple(sorted(siblings&allowed))
  if len(group)!=threads or not siblings<=allowed:raise ValueError("Registered CPU set must contain complete SMT groups")
  pairs.add(group)
 groups=sorted(pairs)
 if {x for g in groups for x in g}!=allowed:raise ValueError("Incomplete registered affinity groups")
 return groups

def initialize(counter, cpus, threads=2):
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    cpus = list(cpus)
    if (not cpus or any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus)
            or len(set(cpus)) != len(cpus) or len(cpus) % threads):
        raise ValueError("cpus must contain distinct nonnegative integers in complete thread groups")
    with counter.get_lock():
        index = counter.value
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("worker index must be a nonnegative integer")
        counter.value += 1
    groups=resource_pairs(cpus,threads)
    os.sched_setaffinity(0,set(groups[index%len(groups)]))
    torch.set_num_threads(threads)


def _validated_search(job):
 search=dict(job['config']['search'])
 if job['arm']!='O' or job['root_mode']!=ROOT_MODE or job['search_mode']!='R' or job['proposal_count']!=4:
  raise ValueError('D3 complete O-search roles')
 for key,value in {'widening_mode':'score_visits','mean_max_alpha':.5,'init_children':4,'n_total_children':4,
  'sibling_similarity_threshold':.8,'max_split_depth':20}.items():
  if search.get(key)!=value:raise ValueError('Registered D2 search changed: '+key)
 if search.get('max_n_repeat',5)!=5:raise ValueError('Repeated action cap changed')
 return search


def _tree_nodes(tree):
    nodes = []
    todo = [tree.root] if tree is not None and tree.root is not None else []
    while todo:
        node = todo.pop()
        nodes.append(node)
        todo.extend(node.children)
    return nodes


def _save_node_metadata(tree, evaluation, tree_id, owner, identity, status, partial=False):
    nodes = _tree_nodes(tree)
    rows = [
        {"node_id": node.node_id,
         "parent_id": node.parent.node_id if node.parent is not None else None,
         "uct_visits": node.n(), **node.widening_metadata(),
         "state_tokens": node.state.cur_molecule[0].tolist(),
         "state_tokens_sha256": digest(node.state.cur_molecule[0].tolist()),
         "state_sentence": node.state.cur_sentence, "cur_step": node.state.cur_step,
         "max_steps": node.state.max_steps}
        for node in nodes
    ]
    payload = {
        "schema_version": 1, "tree_id": tree_id, "owner": owner,
        "arm": identity["arm"], "widening_mode": identity["widening_mode"],
        "mean_max_alpha": identity["mean_max_alpha"], "status": status, "nodes": rows,
        "sibling_similarity_threshold":identity.get("sibling_similarity_threshold"),
        "root_initialization": identity.get("root_initialization"),
        "proposal_count": identity.get("proposal_count"), "root_mode": identity.get("root_mode"),
    }
    if partial:
        payload["partial"] = True
    directory = Path(evaluation) / "widening_nodes"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("%04d.json" % tree_id)
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as output:
        output.write(raw)
    summary = {
        "root_scored_expansion_visits": rows[0]["scored_expansion_visits"] if rows else 0,
        "recorded_node_count": sum(bool(row["scored_expansion_recorded"]) for row in rows),
        "total_widening_events": sum(row["score_widening_events"] for row in rows),
        "widened_node_count": sum(row["score_widening_events"] > 0 for row in rows),
        "max_allowed_children": max((row["allowed_children"] for row in rows), default=0),
        "depth_counts": dict(sorted(Counter(str(row["depth"]) for row in rows).items())),
        "width_counts": dict(sorted(Counter(str(row["allowed_children"]) for row in rows).items())),
    }
    return {
        "node_metadata_file": path.relative_to(Path(evaluation)).as_posix(),
        "node_metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "widening_summary": summary,
    }


def _load_source_adapter(policy,job):
 from .scoring import sha
 if sha(job['adapter'])!=job['adapter_sha256']:raise ValueError('Actual native actor changed')
 policy.load_adapter(job['adapter'])
 if policy.version!=job['policy_version']:raise ValueError('Actor true version differs')


def _static_prefix_library(job):
 from .scoring import sha
 asset=job['asset_entry']['static_prefix'];key=(asset['path'],asset['sha256'],job['target'],job['seed'])
 if sha(asset['path'])!=asset['sha256']:raise ValueError('Own native prefix changed')
 if key not in PREFIX_LIBRARIES:
  if len(PREFIX_LIBRARIES)>=18:raise ValueError('Prefix registry exceeds registered source grid')
  doc=json.loads(Path(asset['path']).read_text());md=dict(doc['metadata'])
  if (md['target'],md['seed'],job['asset_entry']['seed'],job['model_source_seed'])!=(job['target'],job['model_source_seed'],job['model_source_seed'],job['model_source_seed']):raise ValueError('Fixed source44 prefix provenance crossed')
  md.update(search_seed=job['seed'],model_source_seed=job['model_source_seed'])
  rows=doc['rows']
  if len(rows)!=12 or [x['library_index'] for x in rows]!=list(range(12)):raise ValueError('Own twelve prefix inventory')
  PREFIX_LIBRARIES[key]=(md,rows)
 return PREFIX_LIBRARIES[key]


def _prefix_library(job):
    static_metadata, static_rows = _static_prefix_library(job)
    ref = job.get('online_archive')
    if ref is None:
        return static_metadata, static_rows
    if job.get('arm') != 'O':
        raise ValueError('P arm cannot inherit an online prefix archive')
    from .archive import read_archive
    metadata, rows = read_archive(ref, job)
    return metadata, rows


class TrackingScorer(SharedScorer):
    """Observe real returns only; original scorer owns all transactions and rewards."""
    engine = None
    call_count = 0
    current_call_id = None

    def trace_context(self):
        if self.engine is None or self.engine.current is None or self.current_call_id is None:
            raise RuntimeError('First successful commit lacks an authentic scoring context')
        context=self.engine.current
        tokens=list(context['tokens'])
        if any(type(t) is not int or t<0 for t in tokens):
            raise ValueError('Trace contains noninteger actual generation tokens')
        # Decode the exact selected/state sequence; never retokenize SMILES or add EOS.
        if BASE.tokenizer.decode(tokens) != context['sentence']:
            raise ValueError('Authentic trace token/sentence mismatch')
        actual_eos=BASE.tokenizer.eos_token_id in tokens
        if type(context['has_eos']) is not bool or context['has_eos'] != actual_eos:
            raise ValueError('Authentic trace EOS mismatch')
        actual_cap=not actual_eos and len(tokens)>=1024
        if type(context['at_length_cap']) is not bool or context['at_length_cap'] != actual_cap:
            raise ValueError('Authentic trace length-cap mismatch')
        return {'owner':self.owner,'tree_id':self.engine.tree_id,
                'batch_id':context['batch_id'],'node_id':context['node_id'],
                'call_id':self.current_call_id,'kind':context['kind'],'tokens':tokens,
                'sentence':context['sentence'],'has_eos':actual_eos,
                'at_length_cap':actual_cap,'selected_index':context.get('selected_index'),
                'arm':self.engine.arm,'target':self.engine.target,'seed':self.engine.source_seed}

    def score(self, smiles):
        if self.engine is None or self.engine.current is None:
            raise RuntimeError('Real score lacks proposal/terminal context')
        context=self.engine.current
        identity=canonical_identity(smiles)
        call_id=self.call_count;self.call_count+=1
        self.current_call_id=call_id
        base={'call_id':call_id,'batch_id':context['batch_id'],'node_id':context['node_id'],
              'raw_smiles':smiles,**identity}
        self.engine.ledger.write('score_enter',**base)
        before=dict(self.local.stats);start=time.perf_counter()
        try:
            record=super().score(smiles)
        except BaseException as error:
            self.engine.ledger.write('score_error',**base,error_type=type(error).__name__,error=repr(error),
                score_seconds=time.perf_counter()-start)
            raise
        self.engine.ledger.write('score_return',**base,record=record,record_sha256=digest(record),
            cache_hit=self.local.stats['requests']==before['requests'],
            local_oracle_delta=self.local.stats['docking_calls']-before['docking_calls'],
            score_seconds=time.perf_counter()-start)
        self.current_call_id=None
        return record


def run_tree(job, tree_id, iterations):
    global BASE, REGISTRY, REGISTRY_BINDING
    owner = str(job["seed"]) + ":" + str(tree_id)
    stream_seed = (job["seed"] * 1000003 + tree_id * 9176 + 100000) % (2**31 - 1)
    start = time.time()
    log = Path(job["evaluation"]) / "trees" / ("%04d.log" % tree_id)
    with log.open("x") as output, contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        scorer = None
        tree = None
        metadata = None
        ledger = None
        action_ledger = None
        registry_before = {}
        requested_search = job.get("config", {}).get("search", {})
        identity = {
            "sibling_similarity_threshold":job.get("sibling_similarity_threshold"),
            "arm": job.get("arm"), "comparison_arm": job.get("comparison_arm"), "phase": job.get("phase"), "widening_mode": requested_search.get("widening_mode"),
            "proposal_count": job.get("proposal_count"), "root_mode": job.get("root_mode"),
            "assets_manifest": job.get("assets_manifest"),
            "online_archive": job.get("online_archive"),
            "dispatch_successes": job.get("dispatch_successes"),
            "dispatch_epoch":job.get("dispatch_epoch"),"epoch_success_limit":job.get("epoch_success_limit"),
            "mean_max_alpha": requested_search.get("mean_max_alpha", 0.5),
            "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)),
            "process_start_ticks": Path("/proc/self/stat").read_text().split(")")[1].split()[19],
        }
        try:
            search = _validated_search(job)
            c = connect(job["db"])
            try:
                c.execute("UPDATE tree_states SET state='active',detail=? WHERE owner=?", (json.dumps(identity), owner))
            finally:
                c.close()
            random.seed(stream_seed)
            np.random.seed(stream_seed)
            torch.manual_seed(stream_seed)
            _load_source_adapter(BASE, job)
            identity["source_policy_version"] = BASE.version
            identity["model_source_seed"] = job["model_source_seed"]
            identity["search_seed"] = job["seed"]
            identity["adapter_sha256"] = job["adapter_sha256"]
            predictor = None
            from .predictor import PredictorRegistry
            if REGISTRY is None:REGISTRY=PredictorRegistry()
            registry_before=REGISTRY.stats()
            predictor=REGISTRY.for_source(job)
            metadata_source, prefix_rows = _prefix_library(job)
            spec = root_spec(job, tree_id, BASE.tokenizer, metadata_source, prefix_rows)
            scorer = TrackingScorer(job["db"], job["config"], owner)
            state = MolecularProblemState(
                BASE.model, BASE.tokenizer, scorer, torch.tensor([spec['tokens']]),
                cur_step=spec['cur_step'], max_steps=20,
            )
            schedule = search.pop("c_schedule", None)
            if schedule:
                search["c_param"] = schedule[tree_id % len(schedule)]
            search['max_split_depth'] = spec['effective_max_split_depth']
            tree = MCTS(state, MCTSConfig(search_time=iterations, **search))
            # Construct exactly the node run_mcts would create, to record its actual zeros.
            tree.root = MonteCarloTreeSearchNode(state, tree.config, depth=0, node_id='root')
            identity['root_initialization'] = prove_initial_root(tree, spec)
            identity['search_mode'] = 'R'
            ledger_identity={**identity,'target':job['target'],'seed':job['seed'],'tree_id':tree_id,'owner':owner,
                'predictor_identity':predictor.identity}
            ledger=Ledger(Path(job['evaluation'])/'proposals'/('%04d.jsonl'%tree_id),ledger_identity)
            ledger.write('root_initialization', **identity['root_initialization'])
            engine=RolloutSelector(job['arm'],job['target'],job['seed'],tree_id,ledger,predictor,proposal_count=job['proposal_count'])
            action_ledger=ActionLedger(Path(job['evaluation'])/'actions'/('%04d.jsonl'%tree_id),ledger_identity)
            engine.action_ledger=action_ledger
            scorer.engine=engine
            tree.config.rollout_engine=engine
            from .search_chemistry import score_decode
            tree.config.score_decode=score_decode

            def probe():
                nodes = _tree_nodes(tree)
                return {
                    **identity, "visits": tree.root.n() if tree.root else 0,
                    "max_depth": max((node.depth for node in nodes), default=0),
                    "nodes": len(nodes), "time_unix": time.time(),
                    "root_widening_metadata": tree.root.widening_metadata() if tree.root else None,
                    "score_return_pending": True,
                    "observation_phase": "inside_score_before_mcts_backprop",
                }

            scorer.tree_probe = probe
            with torch.no_grad():
                try:
                    tree.run()
                except DockingBudgetExhausted:
                    pass
            nodes = _tree_nodes(tree)
            detail = {
                **identity, "root_visits": tree.root.n() if tree.root else 0,
                "max_depth": max((node.depth for node in nodes), default=0),
                "nodes": len(nodes), "scored_nodes": sum(bool(len(node._values)) for node in nodes),
                "local_docking_calls": scorer.local.stats["docking_calls"],
                "uct_c": tree.config.c_param, "mean_max_alpha": tree.config.mean_max_alpha,
            }
            metadata = _save_node_metadata(tree, job["evaluation"], tree_id, owner, identity, "completed")
            detail.update(metadata)
            detail.update(ledger.metadata(job['evaluation']))
            detail.update(action_ledger.metadata(job['evaluation']))
            detail['predictor_registry_loaded']=REGISTRY.loaded_count if REGISTRY is not None else 0
            detail['predictor_registry_before']=registry_before
            detail['predictor_registry_stats']=REGISTRY.stats() if REGISTRY is not None else {}
            detail['predictor_registry_delta']={key:detail['predictor_registry_stats'].get(key,0)-registry_before.get(key,0)
                for key in ('load_count','eviction_count','load_seconds','cache_hit_count')}
            import resource
            detail['worker_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            scorer.conn.execute("UPDATE tree_states SET state='completed',detail=? WHERE owner=?", (json.dumps(detail), owner))
            scorer.conn.close()
            scorer.local.close()
            return {
                "tree_metrics": detail, "tree": tree_id, "seed": stream_seed,
                "status": "completed", "proposal_count": job["proposal_count"],
                "root_mode": ROOT_MODE, "elapsed_seconds": time.time() - start, "pid": os.getpid(),
            }
        except Exception as exc:
            message = repr(exc)
            traceback.print_exc()
            metadata_error = None
            try:
                metadata = _save_node_metadata(
                    tree, job["evaluation"], tree_id, owner, identity, "failed", partial=True)
            except Exception as save_error:
                metadata_error = repr(save_error)
                traceback.print_exc()
            ledger_metadata = {}
            if ledger is not None:
                try:ledger_metadata=ledger.metadata(job['evaluation'])
                except Exception as le:ledger_metadata={'proposal_ledger_error':repr(le)}
            if action_ledger is not None:
                try:ledger_metadata.update(action_ledger.metadata(job['evaluation']))
                except Exception as le:ledger_metadata['action_ledger_error']=repr(le)
            failed_detail = {
                **identity, "error": message, "partial": True,
                "node_metadata_error": metadata_error, **(metadata or {}), **ledger_metadata,
            }
            cleanup_errors = []
            if scorer is not None:
                try:scorer.local.close()
                except Exception as cleanup:cleanup_errors.append("local_close: "+repr(cleanup))
                for operation in ("rollback", "close"):
                    try:
                        getattr(scorer.conn, operation)()
                    except Exception as cleanup:
                        cleanup_errors.append(operation + ": " + repr(cleanup))
                        traceback.print_exc()
            try:
                release_failed_owner(job["db"], owner, message)
            except Exception as cleanup:
                cleanup_errors.append("release_failed_owner: " + repr(cleanup))
                traceback.print_exc()
            c = None
            try:
                c = connect(job["db"])
                failed_detail["cleanup_error"] = "; ".join(cleanup_errors) if cleanup_errors else None
                c.execute("UPDATE tree_states SET state='failed',detail=? WHERE owner=?", (json.dumps(failed_detail), owner))
            except Exception as cleanup:
                cleanup_errors.append("failed_state_update: " + repr(cleanup))
                traceback.print_exc()
            finally:
                if c is not None:
                    try:
                        c.close()
                    except Exception as cleanup:
                        cleanup_errors.append("failed_state_close: " + repr(cleanup))
                        traceback.print_exc()
            cleanup_error = "; ".join(cleanup_errors) if cleanup_errors else None
            failed_detail["cleanup_error"] = cleanup_error
            return {
                "tree": tree_id, "seed": stream_seed, "status": "failed",
                "arm": identity["arm"], "widening_mode": identity["widening_mode"],
                "mean_max_alpha": identity["mean_max_alpha"], "error": message,
                "cleanup_error": cleanup_error, "node_metadata_error": metadata_error,
                "tree_metrics": failed_detail, "elapsed_seconds": time.time() - start, "pid": os.getpid(),
            }
