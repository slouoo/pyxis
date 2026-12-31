"""Registered multi-seed P512 deep search; no teacher or audit entry."""
import json,os,time,multiprocessing as mp,traceback,shutil,copy,sqlite3,math
from pathlib import Path
from collections import deque
from pyxis.model.morl.common import write_json,append_json
from .common import ROOT,read,need,binding,sha,verify
from .shared import initialize,snapshot,export,connect,gate_snapshot,advance_epoch
from .selector import ROOT_MODE
from .resource_policy import RateTuner

def protocol_check(p,smoke,phase=None):
 cfg=read(verify(p['registered_plan']))
 need(cfg['namespace']==__package__ and cfg['scope']['seeds']==[42,43,44] and len(cfg['scope']['arms'])==1 and cfg['scope']['arms'][0] in ['pareto','hv384_pareto128'],'Single own-trained reward-arm grid')
 need(not smoke and p['phase']=='evaluation' and p['namespace']==__package__,'Formal independent search')
 for key,expected in [('evaluation_success_target',12000),('evaluation_docking_budget',14400),('tree_iterations',2000),('max_tree_runs',2048),('roots_per_job',16),('workers',240)]:need(p[key]==expected,'Registered search '+key)
 need(p['resource']['cpu_ids']==cfg['resources']['static_cpus'],'Static CPU binding')
 need(not any(cfg['scope'][k] for k in ['training','teacher','distillation','cpu_guard','automatic_audit']),'Unexpected stage')
 for rel,h in p['script_sha256'].items():need(sha(ROOT/rel)==h,'Frozen source '+rel)
 for path,h in p['asset_sha256'].items():need(sha(path)==h,'Bound asset '+path)
 for path,h in p['external_dependency_sha256'].items():need(sha(path)==h,'Dependency '+path)
 return True

def prepare_root(root,plan_path,manifest_path):
 cfg=read(plan_path);mf=read(manifest_path);s=cfg['search']
 need(mf['registered_plan']==binding(plan_path) and mf['namespace']==__package__,'Plan/source binding')
 for rel,h in mf['files'].items():need(sha(ROOT/rel)==h,'Frozen source '+rel)
 root=Path(root).resolve();need(root==Path(cfg['root']).resolve() and not(root/'protocol.json').exists(),'Unique registered root')
 verify(cfg['source_assets']);assets=read(cfg['source_assets']['path']);entries=cfg['source_entries'];expected={(t,q) for t in cfg['scope']['targets'] for q in cfg['scope']['seeds']}
 need(len(entries)==len(expected)==18 and {(e['target'],e['seed']) for e in entries}==expected,'Exact18 own-source models')
 root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=False)
 bound={cfg['source_assets']['path']:cfg['source_assets']['sha256'],str(Path(plan_path).resolve()):sha(plan_path)};jobs=[];sources=[]
 for e in entries:
  need(e['seed']==e['search_seed'] and e['actor']['version']==e['source_version'],'Own actor/search seed')
  need(e==next(z for z in assets['entries'] if (z['target'],z['seed'])==(e['target'],e['seed'])),'Source entry drift')
  summ=read(verify(e['source_training']));need(summ['arm']==cfg['scope']['arms'][0] and summ['groups']==512 and summ['final_policy_version']==e['source_version'],'Own reward-arm complete512 groups')
  for z in [e[k] for k in ['actor','source_training','static_prefix','predictor','source_scores','source_trajectories']]+[e['predictor'][k] for k in ['X','y','keys']]:verify(z);bound[z['path']]=z['sha256']
  conf=copy.deepcopy(e['config']);conf['search']['max_split_depth']=20;run=root/'arms'/cfg['scope']['arms'][0]/'runs'/e['target']/str(e['seed']);run.mkdir(parents=True)
  write_json(run/'config.json',conf);entry=dict(comparison_arm=cfg['scope']['arms'][0],target=e['target'],seed=e['seed'],model_source_seed=e['seed'],actor=e['actor'],asset_entry=e,training_summary=e['source_training']);write_json(run/'training_provenance.json',entry);sources.append(entry)
  jobs.append(dict(arm='O',comparison_arm=cfg['scope']['arms'][0],phase='evaluation',search_mode='R',root_mode=ROOT_MODE,proposal_count=4,sibling_similarity_threshold=.8,target=e['target'],seed=e['seed'],model_source_seed=e['seed'],run=str(run),config=conf,state='ready',next_tree=0,active=0,had_tree_failure=False,started=time.time(),adapter=e['actor']['path'],adapter_sha256=e['actor']['sha256'],policy_version=e['source_version'],source_kind='own_KG1_hybrid512_no_teacher',asset_entry=e,assets_manifest=cfg['source_assets'],evaluation=str(run/'evaluation'),db=str(run/'evaluation/cache.sqlite'),online_archive=None,archive_cutoffs=s['archive_cutoffs'],dispatch_successes=0,success_target=12000,evaluation_success_target=12000))
 write_json(root/'SOURCE_PROVENANCE.json',{'sources':sources,'training_reward':cfg['scope']['arms'][0],'source_check':'actual completed KG1 hybrid actor/labels/prefix bindings; no math/chemical provenance audit'})
 from rdkit.Chem import QED
 external={str(Path(QED.__file__).resolve()):sha(QED.__file__)}
 for z in cfg['native'].values():
  if isinstance(z,dict) and 'path' in z:verify(z);bound[z['path']]=z['sha256']
 waves=[{'wave_index':0,'pools':[{'comparison_arm':j['comparison_arm'],'target':j['target'],'seed':j['seed']} for j in jobs]}]
 p=dict(namespace=__package__,method='newtarget-own-trained-arm-deep-MCTS',phase='evaluation',root=str(root),native=cfg['native'],source_manifest=binding(manifest_path),assets_manifest=cfg['source_assets'],targets=cfg['scope']['targets'],seeds=cfg['scope']['seeds'],arms=cfg['scope']['arms'],root_mode=ROOT_MODE,roots_per_job=16,workers=240,gpu_trainers=0,cpu_threads=2,evaluation_success_target=12000,evaluation_docking_budget=14400,tree_iterations=2000,max_tree_runs=2048,depth_limit=20,archive_cutoffs=s['archive_cutoffs'],dispatch_waves=waves,created_unix=time.time(),pid=os.getpid(),smoke=False,maximum_seconds=None,new_training_calls=0,new_optimizer_updates=0,new_predictor_fits=0,adopted_own_predictor_fits=len(jobs),teacher_model_used=False,automatic_audit=False,cpu_guard_disabled_by_user=True,registered_plan=binding(plan_path),script_sha256=mf['files'],asset_sha256=bound,external_dependency_sha256=external,resource={'cpu_ids':cfg['resources']['static_cpus'],'dynamic_guard':False,'kernel_hard_quota':False})
 write_json(root/'protocol.json',p);write_json(root/'REGISTERED_PLAN.json',cfg)
 for rel in mf['files']:
  dst=root/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dst)
 protocol_check(p,False);return root,p,jobs

def capture_checkpoint(job,cutoff):
 from .results import capture
 return capture(job,cutoff)

def finalize(job,protocol):
 run=Path(job['run']);ev=Path(job['evaluation']);s=snapshot(job['db']);n=s['docking_successes']
 need(not job.get('had_tree_failure') and s['inflight']==0,'Actual tree error or pending')
 need(0<n<=protocol['evaluation_success_target'] and s['docking_calls']<=protocol['evaluation_docking_budget'],'Positive output within hard call cap')
 met=n==protocol['evaluation_success_target'];need(met or s['docking_calls']>=protocol['evaluation_docking_budget'] or job['next_tree']>=protocol['max_tree_runs'],'Only registered method stop')
 capture_checkpoint(job,n);export(job['db'],ev/'scores.jsonl');oracle={k:s[k] for k in ['requests','cache_hits','docking_calls','docking_successes','valid_smiles_requests','invalid_smiles_requests','budget_blocked_requests']}
 status='completed' if met else 'budget_exhausted'
 write_json(ev/'summary.json',{'status':status,'oracle':oracle,'source_policy_version':job['policy_version'],'teacher_model_used':False,'new_training_calls':0,'new_optimizer_oracle_calls':0,'final_stats':s})
 write_json(run/'COMPLETED.json',{'status':status,'comparison_arm':job['comparison_arm'],'phase':'evaluation','training_groups':512,'source_policy_version':job['policy_version'],'model_source_seed':job['model_source_seed'],'search_seed':job['seed'],'teacher_model_used':False,'adapter_sha256':job['adapter_sha256'],'elapsed_seconds':time.time()-job['started'],'oracle':oracle})

class WaveScheduler:
    """Pure registered-wave state; pool science and per-pool root limits unchanged."""
    def __init__(self,jobs,waves):
        self.jobs=jobs;self.waves=waves;self.index=0
        keys=[(j["comparison_arm"],j["target"],j["seed"]) for j in jobs]
        expected=[(x["comparison_arm"],x["target"],x["seed"]) for w in waves for x in w["pools"]]
        need(len(keys)==len(set(keys)) and len(expected)==len(set(expected)) and set(keys)==set(expected),"Scheduler complete independent pool grid")
    def members(self):
        if self.index>=len(self.waves):return []
        keys={(x["comparison_arm"],x["target"],x["seed"]) for x in self.waves[self.index]["pools"]}
        return [j for j in self.jobs if (j["comparison_arm"],j["target"],j["seed"]) in keys]
    def may_dispatch(self,j):
        return any(j is x for x in self.members())
    def completed(self):
        members=self.members()
        return bool(members) and all(j["state"]=="completed" and j["active"]==0 for j in members)
    def failed(self):
        return any(j["state"]=="failed" or j["had_tree_failure"] for j in self.members())
    def advance(self):
        need(self.completed(),"Cannot advance before all registered pools complete")
        self.index+=1

def run_jobs(root,protocol,jobs,make_report=False):
    """Run existing prepared jobs. Teacher caller disables report and uses separate roots."""
    root=Path(root).resolve()
    protocol_check(protocol,protocol["smoke"],phase=protocol["phase"])
    allowed=protocol["resource"]["cpu_ids"]
    need(set(allowed).issubset(os.sched_getaffinity(0)) and len(allowed)>=2,"Prepared CPUs escape inherited affinity")
    os.sched_setaffinity(0,set(allowed))
    # Preload only after complete manifest/barrier/hash validation; no CUDA before fork.
    from . import worker
    worker.preload(protocol["native"])
    context=mp.get_context("fork");counter=context.Value("i",0)
    pool=context.Pool(protocol["workers"],initializer=worker.initialize,initargs=(counter,allowed,2))
    active=[];roundrobin=deque(range(len(jobs)));last_heartbeat=0
    scheduler=WaveScheduler(jobs,protocol["dispatch_waves"])
    cfg=read(protocol["registered_plan"]["path"]);policy=cfg["resources"]["adaptive_search"]
    initial=protocol["workers"] if protocol["smoke"] else min(policy["initial_dispatch_slots"],protocol["workers"])
    tuner=RateTuner(initial,protocol["workers"],policy["test_window_seconds"],policy["min_throughput_gain"])
    last_tune=0
    def wave_event(event,**extra):
        append_json(root/"wave_events.jsonl",dict(event=event,wave_index=scheduler.index,time_unix=time.time(),**extra))
    def wave_started():
        wave_event("wave_started",pools=protocol["dispatch_waves"][scheduler.index]["pools"],active_roots=len(active))
    def host_cpu():
        x=list(map(int,Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        return sum(x),x[3]+x[4]
    cpu_previous=host_cpu()
    def event(j,name,**extra):
        append_json(root/"events.jsonl",dict(event=name,arm=j["arm"],comparison_arm=j["comparison_arm"],phase=j["phase"],target=j["target"],seed=j["seed"],time_unix=time.time(),**extra))
    def ready(j):
        ev=Path(j["evaluation"]);ev.mkdir();(ev/"trees").mkdir();(ev/"widening_nodes").mkdir()
        initialize(j["db"],protocol["evaluation_success_target"],protocol["evaluation_docking_budget"],protocol["archive_cutoffs"][0] if j["arm"]=="O" else None)
        from .search_chemistry import UtilityScorer as CoreScorer
        write_json(ev/"config.json",dict(scoring_metadata=CoreScorer(j["config"]).metadata,scoring=j["config"],
            sampling_device="cpu",adapter_sha256=j["adapter_sha256"],source_policy_version=j["policy_version"]))
        j["state"]="evaluation";event(j,"evaluation_started")
    def materialize_archives(j):
        if j["arm"] == "P":
            return None
        from .archive import ensure_archives
        metadata,rows=worker._static_prefix_library(j)
        return ensure_archives(j,worker.BASE.tokenizer,metadata,rows,j["archive_cutoffs"])
    try:
        for j in jobs:ready(j)
        wave_started()
        stopping=False
        while True:
            stop_path=root/'STOP_REQUESTED.json'
            if protocol['maximum_seconds'] is not None and time.time()-protocol['created_unix']>=protocol['maximum_seconds'] and not stop_path.exists():
                try:
                    with stop_path.open('x') as stop_file:json.dump({'reason':'registered_smoke_wall_limit','time_unix':time.time()},stop_file)
                except FileExistsError:pass
            stopping=stop_path.exists()
            for item in active[:]:
                handle,j=item
                if not handle.ready():continue
                result=handle.get();active.remove(item);j["active"]-=1
                append_json(Path(j["evaluation"])/"trees.jsonl",result)
                wave_event("tree_finished",comparison_arm=j["comparison_arm"],target=j["target"],seed=j["seed"],
                    tree=result["tree"],status=result["status"],active_roots=len(active),pool_active_roots=j["active"])
                if result["status"]!="completed":
                    j["had_tree_failure"]=True;event(j,"tree_failed",detail=result)
                if result.get("cleanup_error"):raise RuntimeError("O3 cleanup failed; preserve all reservations: "+str(result))
            states={id(j):snapshot(j["db"]) for j in jobs if j["state"]=="evaluation"}
            for j in jobs:
                if j["state"]!="evaluation":continue
                state=states[id(j)]
                terminal=(j["had_tree_failure"] or state["docking_successes"]>=protocol["evaluation_success_target"]
                    or state["docking_calls"]>=protocol["evaluation_docking_budget"] or j["next_tree"]>=protocol["max_tree_runs"])
                if terminal and j["active"]==0:
                    try:
                        materialize_archives(j)
                        finalize(j,protocol);j["state"]="completed";event(j,"completed")
                    except Exception as exc:j["state"]="failed";event(j,"failed",reason=repr(exc))
            if scheduler.failed():stopping=True
            if scheduler.completed():
                completions=[]
                for j in scheduler.members():
                    st=snapshot(j["db"]);need(st["inflight"]==0 and (st["docking_successes"]==protocol["evaluation_success_target"] or st["docking_calls"]>=protocol["evaluation_docking_budget"] or j["next_tree"]>=protocol["max_tree_runs"]),"Wave requires idle complete pool");completions.append(dict(comparison_arm=j["comparison_arm"],target=j["target"],seed=j["seed"],
                        successes=st["docking_successes"],calls=st["docking_calls"],pending=st["inflight"],completion=binding(Path(j["run"])/"COMPLETED.json")))
                wave_event("wave_completed",pools=completions,active_roots=len(active))
                need(not active,"Wave advance requires global idle barrier");scheduler.advance()
                if scheduler.members() and not stopping:wave_started()
            for j in jobs:
                if stopping or not scheduler.may_dispatch(j) or j["state"]!="evaluation" or j["arm"]!="O" or j["had_tree_failure"] or j["active"]!=0:continue
                gate=gate_snapshot(j["db"]);state=snapshot(j["db"])
                if gate["success_limit"]<protocol["evaluation_success_target"] and state["docking_successes"]==gate["success_limit"] and state["inflight"]==0:
                    if gate["success_limit"] in (3000,6000):capture_checkpoint(j,gate["success_limit"])
                    ref=materialize_archives(j)
                    if ref is None or ref["cutoff"]!=gate["success_limit"]:raise ValueError("Epoch archive barrier mismatch")
                    limits=protocol["archive_cutoffs"]+[protocol["evaluation_success_target"]]
                    new_limit=limits[limits.index(gate["success_limit"])+1]
                    step=advance_epoch(j["db"],gate["epoch"],gate["success_limit"],new_limit,j["active"])
                    append_json(Path(j["evaluation"])/"epochs.jsonl",dict(**step,archive=ref,time_unix=time.time()))
                    event(j,"epoch_advanced",**step,archive=ref)
                    states[id(j)]=snapshot(j["db"])
            if time.monotonic()-last_tune>=30:
                total_success=sum(snapshot(j["db"])["docking_successes"] for j in jobs)
                decision=tuner.update(time.monotonic(),total_success,len(active))
                if decision:
                    append_json(root/"RESOURCE_TUNING.jsonl",dict(time_unix=time.time(),**decision))
                last_tune=time.monotonic()
            idle_checks=0
            while not stopping and not (root/"PAUSE_DISPATCH").exists() and len(active)<tuner.limit and idle_checks<len(jobs):
                idx=roundrobin.popleft();roundrobin.append(idx);j=jobs[idx]
                if not scheduler.may_dispatch(j) or j["state"]!="evaluation" or j["had_tree_failure"] or j["active"]>=protocol["roots_per_job"]:
                    idle_checks+=1;continue
                state=states[id(j)]
                if (state["docking_successes"]+state["inflight"]>=protocol["evaluation_success_target"]
                    or state["docking_calls"]>=protocol["evaluation_docking_budget"] or j["next_tree"]>=protocol["max_tree_runs"]):
                    idle_checks+=1;continue
                gate=gate_snapshot(j["db"])
                if j["arm"]=="O" and state["docking_successes"]+state["inflight"]>=gate["success_limit"]:
                    idle_checks+=1;continue
                archive_ref=materialize_archives(j)
                fresh=snapshot(j["db"])
                # Concurrent commits may cross another fixed cutoff during materialization.
                # Retry at most the finite five newly reached archives; never stop active trees.
                while j["arm"] == "O" and any(c <= fresh["docking_successes"] and
                        (archive_ref is None or c > archive_ref["cutoff"]) for c in j["archive_cutoffs"]):
                    archive_ref=materialize_archives(j);fresh=snapshot(j["db"])
                if (fresh["docking_successes"]+fresh["inflight"]>=gate["success_limit"]
                    or fresh["docking_calls"]>=protocol["evaluation_docking_budget"]):
                    states[id(j)]=fresh;idle_checks+=1;continue
                dispatched=dict(j,wave_index=scheduler.index,online_archive=archive_ref,
                    dispatch_successes=fresh["docking_successes"],
                    remaining_success_budget=protocol["evaluation_success_target"]-fresh["docking_successes"],dispatch_epoch=gate["epoch"],epoch_success_limit=gate["success_limit"])
                tree=j["next_tree"];j["next_tree"]+=1;j["active"]+=1
                dispatch=dict(wave_index=scheduler.index,tree=tree,owner=str(j["seed"])+":"+str(tree),arm=j["arm"],comparison_arm=j["comparison_arm"],phase=j["phase"],target=j["target"],
                    seed=j["seed"],online_archive=archive_ref,dispatch_successes=fresh["docking_successes"],
                    remaining_success_budget=protocol["evaluation_success_target"]-fresh["docking_successes"],dispatch_epoch=gate["epoch"],epoch_success_limit=gate["success_limit"],time_unix=time.time())
                connection=connect(j["db"])
                connection.execute("INSERT INTO tree_states VALUES(?,?,?)",(dispatch["owner"],"dispatched",json.dumps(dispatch)));connection.close()
                append_json(Path(j["evaluation"])/"dispatches.jsonl",dispatch)
                active.append((pool.apply_async(worker.run_tree,(dispatched,tree,protocol["tree_iterations"])),j));idle_checks=0
                append_json(root/"wave_events.jsonl",dict(event="tree_dispatched",wave_index=scheduler.index,
                    time_unix=dispatch["time_unix"],comparison_arm=j["comparison_arm"],target=j["target"],seed=j["seed"],
                    tree=tree,active_roots=len(active),pool_active_roots=j["active"]))
            if time.time()-last_heartbeat>=30:
                now=host_cpu();utilization=100*(1-(now[1]-cpu_previous[1])/max(1,now[0]-cpu_previous[0]));cpu_previous=now
                brief=dict(time_unix=time.time(),wave_index=scheduler.index,host_cpu_busy_pct=utilization,active_trees=len(active),dispatch_limit=tuner.limit,gpu_trainers=0,
                    jobs=[dict(arm=j["arm"],comparison_arm=j["comparison_arm"],phase=j["phase"],target=j["target"],seed=j["seed"],state=j["state"],active_trees=j["active"],
                        trees_started=j["next_tree"],had_tree_failure=j["had_tree_failure"],oracle=snapshot(j["db"])) for j in jobs])
                append_json(root/"progress.jsonl",brief);print(json.dumps(brief),flush=True);last_heartbeat=time.time()
            if stopping and not active:
                for j in jobs:
                    if j['state'] not in ('completed','failed'):j['state']='stopped';event(j,'stopped',reason='STOP_REQUESTED; active trees drained')
                break
            if all(j["state"] in ("completed","failed") for j in jobs):break
            time.sleep(.5)
        pool.close();pool.join()
        status="completed" if all(j["state"]=="completed" for j in jobs) else "incomplete"
        write_json(root/"FINAL_STATUS.json",dict(status=status,completed_runs=sum(j["state"]=="completed" for j in jobs),
            jobs=[{k:j[k] for k in ("arm","comparison_arm","phase","target","seed","state")} for j in jobs],
            elapsed_seconds=time.time()-protocol["created_unix"],smoke=protocol["smoke"],stop_requested=stopping))
        if status!="completed":
            write_json(root/"COMPARISON_STATUS.json",dict(status="incomplete",reason="Failed evaluation runs"))
            raise RuntimeError("DS1 search incomplete; preserve outputs and real failure")
    except BaseException as error:
        traceback.print_exc();pool.terminate();pool.join()
        write_json(root/"FAILED.json",dict(error=repr(error),time_unix=time.time(),reservations_preserved=True))
        raise

    return root,protocol,jobs



