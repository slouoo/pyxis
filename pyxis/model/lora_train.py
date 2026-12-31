import os,sys,json,time,math,hashlib,pathlib,datetime,subprocess,random,traceback,statistics,itertools
from pyxis.config import MORL_ROOT as B
P = pathlib.Path(os.environ.get("PYXIS_BATCH_PREP", B / "training"))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(p):return json.loads(pathlib.Path(p).read_text())

def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for z in iter(lambda:f.read(1024*1024),b''):h.update(z)
 return h.hexdigest()

def binding(p):return {'path':str(pathlib.Path(p).resolve()),'sha256':sha(p)}

def new(p,d):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())

def append(p,d):
 with pathlib.Path(p).open('a') as f:f.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n');f.flush()

def stage(arm,index,switch=384):
 if arm not in ('weighted','pareto','hypervolume','hv384_pareto128'):raise ValueError('Unknown reward arm')
 return ('hypervolume' if index<switch else 'pareto') if arm=='hv384_pareto128' else arm

def identity(pid):
 try:
  s=pathlib.Path('/proc')/str(pid)/'stat';v=s.read_text().rsplit(')',1)[1].split()
  return {'pid':pid,'start_ticks':v[19],'state':v[0]}
 except (FileNotFoundError,ProcessLookupError):return None

def setup(cfg):
 os.sched_setaffinity(0,set(cfg['resources']['static_cpus']))
 for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
 os.environ['MKL_THREADING_LAYER']='GNU';os.environ.pop('MKL_SERVICE_FORCE_INTEL',None)
 import resource
 for k in (resource.RLIMIT_NOFILE,resource.RLIMIT_NPROC):
  _,hard=resource.getrlimit(k)
  if hard!=-1 and hard<4096:raise RuntimeError('Insufficient process/FD hard limit')
  resource.setrlimit(k,(4096,hard))

def make_policy(cfg,device='cuda'):
 import torch
 if str(device).startswith('cuda'):
  torch.cuda.init()
  print(json.dumps({'event':'CUDA_READY_BEFORE_MODEL_LOAD','utc':utc(),'free_total_bytes':torch.cuda.mem_get_info()}),flush=True)
 from pyxis.model.native_policy import NativePolicy
 n=cfg['native']
 return NativePolicy(base_checkpoint=n['base_checkpoint']['path'],base_sha256=n['base_checkpoint']['sha256'],vocab_path=n['vocab']['path'],vocab_sha256=n['vocab']['sha256'],device=device,rank=8,alpha=16,source_model_path=n['source_model']['path'])

def tensor_hash(policy,trainable):
 h=hashlib.sha256()
 for n,v in sorted(policy.model.named_parameters()):
  if v.requires_grad==trainable:h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def save_snapshot(path,policy,opt,guide,groups,updates):
 import torch,numpy as np
 # Evidence only; no assertion of exact CUDA or tree resume.
 torch.save({'adapter':{n:v.detach().cpu() for n,v in policy.model.named_parameters() if v.requires_grad},'optimizer':opt.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'guide':guide.state_dict(),'groups':groups,'actual_updates':updates,'exact_cuda_resume_validated':False},path)

def train(arm,target,seed,smoke=False):
 cfg=verify();setup(cfg);import numpy as np,torch
 from pyxis.model.morl.hypervolume import HypervolumeGuide
 from pyxis.model.morl.pareto import advantages
 from pyxis.model.morl.optimization import update_group
 from pyxis.search.runtime.scoring import BatchScorer
 root=pathlib.Path(cfg['root'])/('validation_smoke' if smoke else 'training')/arm/target/str(seed)
 root.mkdir(parents=True,exist_ok=False)
 groups=4 if smoke else 512;switch=3 if smoke else 384
 new(root/'CLAIM.json',{'created_utc':utc(),'identity':identity(os.getpid()),'arm':arm,'target':target,'seed':seed,'smoke':smoke,'plan':binding(P/'PLAN.json')})
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 scorer=None;start=time.monotonic();updates=0;completed=0
 try:
  policy=make_policy(cfg);policy.model.float().eval()
  assert policy.version==0 and all(bool((v==0).all()) for n,v in policy.model.named_parameters() if n.endswith('.b'))
  base=tensor_hash(policy,False);initial=tensor_hash(policy,True)
  new(root/'initialization.json',{'native_base':cfg['native']['base_checkpoint'],'base_tensor_sha256':base,'initial_adapter_tensor_sha256':initial,'fresh_optimizer':True,'seed':seed,'reference':'native base, all LoRA disabled','initial_version':0})
  opt=torch.optim.AdamW(policy.trainable_parameters(),lr=2e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
  guide=HypervolumeGuide([.75,.2,.05],reference=[0,0,0],ema_decay=.9,gain_scale=.001,contract={'arm':arm,'target':target,'seed':seed,'plan':binding(P/'PLAN.json')})
  initialize_sa_before_threads()
  scorer=BatchScorer(config(cfg,target),root,max_docking_calls=groups*8,workers=8)
  torch.cuda.reset_peak_memory_stats()
  for i in range(groups):
   trajectories=[policy.sample(max_tokens=256,max_fragments=10,prefix=None) for _ in range(8)]
   assert all(t.source=='direct_policy' and t.prefix_length==1 and t.policy_version==policy.version for t in trajectories)
   records=scorer.score_batch([t.smiles if t.termination=='eos' else None for t in trajectories])
   mode=stage(arm,i,switch);batch=guide.prepare(records)
   adv=batch.advantages if mode=='hypervolume' else advantages(records,[.75,.2,.05],mode)
   for j,(t,rec,a) in enumerate(zip(trajectories,records,adv)):
    append(root/'trajectories.jsonl',{'group_index':i,'candidate_index':j,'stage':mode,'trajectory':t.to_dict(),'record':rec,'advantage':float(a),'hv_gain':batch.diagnostics['individual_gains'][j]})
   apply=max(abs(float(a)) for a in adv)>=1e-8
   metrics=update_group(policy,opt,trajectories,adv,.2,.02) if apply else {'skipped':'zero group advantage'}
   updates+=int(apply);assert policy.version==updates
   guide.commit(batch);completed=i+1
   row={'created_utc':utc(),'time_unix':time.time(),'arm':arm,'target':target,'seed':seed,'group':i+1,'stage':mode,'actual_updates':updates,'optimizer_update_applied':apply,'oracle':dict(scorer.stats),'metrics':metrics,'hv':batch.diagnostics,'elapsed_seconds':time.monotonic()-start,'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
   append(root/'metrics.jsonl',row)
   if (i+1) in (128,256,384,512) or i+1==groups:
    policy.save_adapter(root/('adapter_group_%04d.pt'%i))
    save_snapshot(root/('snapshot_group_%04d.pt'%i),policy,opt,guide,i+1,updates)
   if (i+1)%8==0 or i+1==groups:print(json.dumps({k:row[k] for k in ['arm','target','seed','group','actual_updates','elapsed_seconds','oracle']}),flush=True)
  scorer.close()
  assert tensor_hash(policy,False)==base
  final=root/('adapter_group_%04d.pt'%(groups-1))
  out={'status':'completed','created_utc':utc(),'arm':arm,'target':target,'seed':seed,'smoke':smoke,'groups':groups,'actual_updates':updates,'skipped_groups':groups-updates,'final_policy_version':policy.version,'adapter':binding(final),'base_unchanged':True,'oracle':dict(scorer.stats),'elapsed_seconds':time.monotonic()-start,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'plan':binding(P/'PLAN.json')}
  new(root/'summary.json',out);new(root/'COMPLETED.json',{'summary':binding(root/'summary.json')})
 except BaseException:
  if scorer:scorer.close()
  new(root/'FAILED.json',{'created_utc':utc(),'traceback':traceback.format_exc(),'actual_groups':completed,'actual_updates':updates,'oracle':dict(scorer.stats) if scorer else None});raise

def initialize_sa_before_threads():
 from pyxis.docking import sascorer as sa
 if sa._fscores is None:sa.readFragmentScores()
 if not isinstance(sa._fscores,dict):raise RuntimeError('SA initialization did not finish before worker threads')


def verify():
 cfg=read(P/'PLAN.json')
 for rel,digest in read(P/'SOURCE_MANIFEST.json')['files'].items():
  if sha(B/rel)!=digest:raise RuntimeError('Frozen source changed '+rel)
 for a in cfg['native'].values():
  if isinstance(a,dict) and 'path'in a:assert sha(a['path'])==a['sha256']
 return cfg
def config(cfg,target):
 v=read(cfg['scoring']['path']);v['target']=target;v['target_geometry']=cfg['geometries'][target]
 assert v['weights']==[.75,.2,.05] and v['activity_bounds']==[0,15]
 return v
if __name__=='__main__':
 train(sys.argv[1],sys.argv[2],int(sys.argv[3]),len(sys.argv)>4 and sys.argv[4]=='smoke')
