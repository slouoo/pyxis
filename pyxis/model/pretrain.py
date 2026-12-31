import os,sys,json,time,math,hashlib,random,argparse,traceback,contextlib
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .stereolinkgpt import NativeConfig,build_native,sha256_file
from .data_module import MolecularViews,make_microbatches,collate
from .token_checks import render_tokens,token_report
CLAIMED=False

def read_native_config(payload,plan):
 m=plan['model']
 if plan['model_name']!='StereoLinkGPT-native-v1' or m['initialization_kind']!='random_from_scratch':raise ValueError('native model/initialization registration mismatch')
 name=m['config_file']
 if Path(name).name!=name or name in ('','.','..'):raise ValueError('plain native config filename required')
 path=payload/name
 if sha256_file(path)!=m['config_sha256']:raise ValueError('native config SHA mismatch')
 config=NativeConfig(**read(path))
 if config.vocab_size!=700 or m['parameter_count']!=38906368:raise ValueError('registered native vocabulary/parameter count mismatch')
 if type(m['initialization_seed']) is not int or m['initialization_seed']<0:raise ValueError('native initialization seed required')
 return config,m['config_sha256']

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def atomic(p,obj):
 p=Path(p);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');os.replace(str(t),str(p))
def exclusive_json(p,obj):
 p=Path(p);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n')
 try:os.link(str(t),str(p))
 finally:t.unlink()
def add_event(out,obj):
 with (out/'events.jsonl').open('a') as f:f.write(json.dumps({'created_utc':now(),**obj})+'\n')
def categories(vocab):
 ts=vocab['tokens'];mapping={'all':list(range(len(ts))),'port':[i for i,t in enumerate(ts) if t.startswith('[PORT_')],'stereo':[i for i,t in enumerate(ts) if '@' in t or t in ('/','\\')],'bond':[i for i,t in enumerate(ts) if t in ('-','=','#',':','/','\\')],'boundary':[ts.index('[SEP]'),ts.index('[EOS]')],'eos':[ts.index('[EOS]')]}
 return mapping
def nexttoken_losses(logits,targets):
 flat=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.reshape(-1),ignore_index=-100,reduction='none').view_as(targets)
 mask=targets!=-100;counts=mask.sum(1);assert bool((counts>0).all())
 return (flat*mask).sum(1)/counts,flat,mask

def optimizer_for(model,plan):
 decay=[];no_decay=[]
 for name,p in model.named_parameters():
  if name.endswith('bias') or p.ndim<2 or name=='tok_emb.weight':no_decay.append(p)
  else:decay.append(p)
 assert len({id(p) for p in decay+no_decay})==len(list(model.parameters())), 'optimizer parameters must be unique'
 assert sum(p is model.tok_emb.weight for p in no_decay)==1 and not any(p is model.tok_emb.weight for p in decay), 'tied embedding must appear once with no decay'
 t=plan['training'];return torch.optim.AdamW([{'params':decay,'weight_decay':t['weight_decay']},{'params':no_decay,'weight_decay':0}],lr=t['learning_rate_peak'],betas=tuple(t['betas']),eps=t['eps'])
def lr_at(step,total,plan):
 t=plan['training'];warm=max(1,int(total*t['warmup_fraction']));peak=t['learning_rate_peak']
 if step<warm:return peak*(step+1)/warm
 progress=min(1,max(0,(step-warm)/max(1,total-warm)))
 return peak*(t['learning_rate_final_fraction']+(1-t['learning_rate_final_fraction'])*.5*(1+math.cos(math.pi*progress)))
def cpu_tree(v):
 if torch.is_tensor(v):return v.detach().cpu()
 if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
 if isinstance(v,list):return [cpu_tree(x) for x in v]
 if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
 return v

def model_hash(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def sync_hash(model,world):
 local=model_hash(model);arr=[None]*world;dist.all_gather_object(arr,local)
 if len(set(arr))!=1:raise ValueError('DDP model state differs across ranks')
 return local

def memory_probe(payload,plan,rank,device):
 results=[];selection=None
 for micro in plan['training']['micro_candidates_per_gpu']:
  model=opt=x=y=logits=seq=loss=None;passed=True;error=None;allocated=reserved=0
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
  try:
   model=build_native(read_native_config(payload,plan)[0],plan['model']['initialization_seed'])[0].to(device).train();opt=optimizer_for(model,plan)
   # This synthetic resource-only update is discarded before any real-data smoke.
   x=torch.full((micro,1023),16,dtype=torch.long,device=device);y=x.clone();y[:,-1]=2
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):logits=model(x);seq,_,_=nexttoken_losses(logits,y);loss=seq.mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();torch.cuda.synchronize()
   allocated=torch.cuda.max_memory_allocated(device);reserved=torch.cuda.max_memory_reserved(device)
   total=torch.cuda.get_device_properties(device).total_memory
   passed=reserved<=(1-plan['tests']['memory_headroom_fraction'])*total
  except RuntimeError as e:
   if 'out of memory' not in str(e).lower():raise
   passed=False;error=str(e);allocated=torch.cuda.max_memory_allocated(device);reserved=torch.cuda.max_memory_reserved(device)
  finally:
   x=y=logits=seq=loss=opt=model=None;torch.cuda.empty_cache()
  flag=torch.tensor([int(passed),allocated,reserved],dtype=torch.long,device=device)
  dist.all_reduce(flag[:1],op=dist.ReduceOp.MIN);dist.all_reduce(flag[1:],op=dist.ReduceOp.MAX)
  results.append({'micro_per_gpu':micro,'all_three_passed':bool(flag[0]),'max_allocated_bytes':int(flag[1]),'max_reserved_bytes':int(flag[2]),'local_error':error,'synthetic_only_discarded':True})
  if flag[0]:selection=micro;break
 if selection is None:raise RuntimeError('No registered 3GPU microbatch satisfies worst1024 memory headroom')
 return selection,results

def validate(model,data,micro,rank,world,device,cats,limit=None):
 model.eval();order=np.arange(min(len(data),limit or len(data)),dtype=np.int64)
 loader=DataLoader(data,batch_sampler=make_microbatches(order,micro,1,world,rank),collate_fn=collate,num_workers=0,pin_memory=True)
 # seqNLLsum/mothercount, per-category CE sum/targetcount/correct
 totals=torch.zeros(2+3*len(cats),dtype=torch.float64,device=device)
 with torch.no_grad():
  for b in loader:
   x=b['input_ids'].to(device,non_blocking=True);y=b['targets'].to(device,non_blocking=True);weights=b['weights'].to(device)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):logits=model(x)
   per,flat,mask=nexttoken_losses(logits,y);pred=logits.argmax(-1);totals[0]+=(per*weights).sum();totals[1]+=weights.sum()
   for j,(name,ids) in enumerate(cats.items()):
    selected=mask.clone() if name=='all' else torch.zeros_like(mask)
    if name!='all':
     for token in ids:selected|=(y==token)
    selected&=mask;weighted=selected*weights[:,None]
    totals[2+j*3]+=(flat*weighted).sum();totals[3+j*3]+=weighted.sum();totals[4+j*3]+=((pred==y)*weighted).sum()
 dist.all_reduce(totals)
 if not bool(torch.isfinite(totals).all()):raise FloatingPointError('nonfinite validation')
 assert int(totals[1])==len(order), 'validation mother coverage'
 values=totals.cpu().tolist();report={'mothers':int(values[1]),'mother_mean_nll':values[0]/values[1],'categories':{}}
 for j,name in enumerate(cats):
  a,n,correct=values[2+j*3:5+j*3];report['categories'][name]={'tokens':int(n),'token_mean_nll':a/n if n else None,'token_accuracy':correct/n if n else None}
 model.train();return report

def reconstruction_check(data_root,data,vocab,n=128):
 positions=np.linspace(0,len(data)-1,min(n,len(data)),dtype=int);records=[]
 for pos in positions:
  b=data[int(pos)];ids=b['ids'].tolist();check=token_report(ids,vocab)
  if not check['passed_token_checks']:raise ValueError('ground-truth token/string or typed-port grammar check failed: '+str(check))
  records.append({'mother_id':int(b['mother_id']),'view_row':int(b['row']),'tokens':len(ids),'check':check})
 return {'passed':True,'checked':len(records),'records':records,'scope':'ground_truth_token_string_and_typed_port_grammar_only','chemical_graph_reconstruction_measured_on_hangzhou':False,'chemical_graph_stereo_audit':'HF exact RDKit2024.03.6 full source independent raw audit bound to dataset and received-copy all-file hashes','source_raw_audit_sha256':sha256_file(data_root/'reports/DATASET_RAW_AUDIT.json')}

def generation_report(model,data_root,vocab,n,rank,device,out,tag):
 model.eval();rows=[];generator=torch.Generator(device=device);generator.manual_seed(20261009+rank*10000+sum(ord(c) for c in tag))
 with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
  for j in range(n):
   r=model.generate_tokens([1],max_total=1024,eos_id=2,temperature=.8,top_k=32,generator=generator)
   r.update({'rank':rank,'sample_index':j,'sequence':render_tokens([vocab['tokens'][i] for i in r['token_ids']]),'token_checks':token_report(r['token_ids'],vocab),'chemical_valid':None,'identity':None,'chemical_evaluation_status':'not_measured_on_Hangzhou','docking_not_evaluated':True});rows.append(r)
 with (out/(tag+'_generation_rank'+str(rank)+'.jsonl')).open('x') as f:
  for r in rows:f.write(json.dumps(r)+'\n')
 counts=torch.tensor([len(rows),sum(x['termination']=='eos' for x in rows),sum(x['token_checks']['passed_token_checks'] for x in rows)],dtype=torch.long,device=device);dist.all_reduce(counts)
 model.train();return {'generated':int(counts[0]),'true_eos':int(counts[1]),'token_grammar_passed':int(counts[2]),'chemical_valid_rate':None,'raw_files':tag+'_generation_rank[0..2].jsonl','no_fake_eos_or_resampling':True,'chemical_graph_or_stereo_quality_not_evaluated':True,'docking_not_evaluated':True}

def save_checkpoint(model,opt,out,step,epoch,plan,rank,world,validation,best):
 rng={'rank':rank,'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state()};allrng=[None]*world;dist.all_gather_object(allrng,rng)
 path=out/('checkpoint_step%08d_epoch%02d.pt'%(step,epoch))
 if rank==0:
  assert not path.exists();tmp=path.with_name(path.name+'.tmp')
  torch.save({'state_dict':cpu_tree(model.state_dict()),'optimizer':cpu_tree(opt.state_dict()),'rng_by_rank':allrng,'step':step,'completed_epoch':epoch,'plan':plan,'validation':validation,'model_config':vars(model.config),'vocabulary_size':700,'exact_cuda_resume_verified':False},str(tmp));os.link(str(tmp),str(path));tmp.unlink()
  pointer={'created_utc':now(),'checkpoint':str(path),'sha256':sha256_file(path),'step':step,'completed_epoch':epoch,'validation':validation}
  atomic(out/'LAST.json',pointer)
  if best:atomic(out/'BEST.json',pointer)
 dist.barrier()

def train_main(args):
 global CLAIMED
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
 assert world==3 and torch.cuda.device_count()==3, 'exactly 3 allocated/visible GPUs required'
 assert os.environ.get('SLURM_JOB_ID'), 'training must run in Slurm'
 torch.set_num_threads(4);torch.cuda.set_device(local);device=torch.device('cuda',local)
 dist.init_process_group('nccl',timeout=timedelta(minutes=20))
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True);data_root=Path(args.data);payload=Path(args.payload);plan=read(payload/args.plan_file);vocab=read(data_root/'VOCAB.json')
 assert len(vocab['tokens'])==700 and vocab['tokens'][:591]==(payload/'assets/BASE_VOCAB.txt').read_text().splitlines()
 assert read(data_root/'DATA_PREPARATION_COMPLETED.json')['ready_for_training_dataset'] is True
 if rank==0:exclusive_json(out/'TRAINING_CLAIM.json',{'created_utc':now(),'job_id':os.environ['SLURM_JOB_ID'],'rank_count':world,'pid':os.getpid(),'mode':args.mode,'plan_sha256':sha256_file(payload/args.plan_file),'model_name':plan['model_name'],'model_config_sha256':plan['model']['config_sha256'],'initialization_kind':'random_from_scratch','data_sha256':sha256_file(data_root/'DATASET.json'),'no_lora_or_activity_labels':True})
 dist.barrier();CLAIMED=True
 train=MolecularViews(data_root,'train');val=MolecularViews(data_root,'validation');cats=categories(vocab)
 if args.mode=='smoke':
  micro,resource=memory_probe(payload,plan,rank,device)
  if rank==0:exclusive_json(out/'MICRO_SELECTION.json',{'created_utc':now(),'micro_per_gpu':micro,'accumulation':192//(micro*world),'global_mothers_per_update':192,'synthetic_resource_probe':resource})
 else:micro=args.micro;assert micro in plan['training']['micro_candidates_per_gpu']
 accum=192//(micro*world)
 config,model_config_sha=read_native_config(payload,plan)
 model,initialization=build_native(config,plan['model']['initialization_seed'])
 if initialization['parameter_count']!=plan['model']['parameter_count']:raise ValueError('actual native parameter count mismatch')
 model=model.to(device);initial_hash=sync_hash(model,world)
 random.seed(20261009+rank);np.random.seed(20261009+rank);torch.manual_seed(20261009+rank);torch.cuda.manual_seed_all(20261009+rank)
 opt=optimizer_for(model,plan);ddp=DDP(model,device_ids=[local],broadcast_buffers=False)
 if rank==0:
  atomic(out/'MODEL_INITIALIZATION.json',{'created_utc':now(),'model_name':plan['model_name'],'initialization_kind':'random_from_scratch','random_seed':plan['model']['initialization_seed'],'model_config_sha256':model_config_sha,'parameter_count':initialization['parameter_count'],'fresh_native_not_smoke_checkpoint':True,'FRAGPT_warmstart':False,'pretrained_checkpoint_reads':0,'native_initialization':initialization,'initial_state_sha256':initial_hash,'all_parameters_trainable':True})
  atomic(out/'RECONSTRUCTION_CHECK.json',reconstruction_check(data_root,val,vocab,128))
 dist.barrier()
 baseline=validate(model,val,micro,rank,world,device,cats,512 if args.mode=='smoke' else None)
 if rank==0:atomic(out/'BASELINE_VALIDATION.json',baseline)
 maxepochs=1 if args.mode=='smoke' else plan['training']['max_epochs'];steps_per_epoch=math.ceil((8192 if args.mode=='smoke' else len(train))/192);total=steps_per_epoch*plan['training']['max_epochs']
 global_step=0;best=float('inf');patience_best=float('inf');best_epoch=-1;epochs_completed=0;started=time.monotonic();all_mothers=0;all_tokens=0
 for epoch in range(maxepochs):
  train.set_epoch(epoch);order=train.training_order(20261009,epoch,bucket_size=4096)
  if args.mode=='smoke':order=order[:8192]
  loader=DataLoader(train,batch_sampler=make_microbatches(order,micro,accum,world,rank),collate_fn=collate,num_workers=0,pin_memory=True)
  iterator=iter(loader);steps=math.ceil(len(order)/192);ddp.train();epoch_seen=0
  for update in range(steps):
   batches=[next(iterator) for _ in range(accum)]
   count=torch.tensor(sum(float(b['weights'].sum()) for b in batches),device=device);dist.all_reduce(count);assert count>0
   lr=lr_at(global_step,total,plan)
   for group in opt.param_groups:group['lr']=lr
   opt.zero_grad(set_to_none=True);local_metrics=torch.zeros(4,dtype=torch.float64,device=device)
   for j,b in enumerate(batches):
    x=b['input_ids'].to(device,non_blocking=True);y=b['targets'].to(device,non_blocking=True);weights=b['weights'].to(device)
    sync=ddp.no_sync() if j<accum-1 else contextlib.nullcontext()
    with sync:
     with torch.autocast(device_type='cuda',dtype=torch.bfloat16):logits=ddp(x)
     seq,_,mask=nexttoken_losses(logits,y);numerator=(seq*weights).sum();loss=numerator*world/count
     if not torch.isfinite(loss):raise FloatingPointError('nonfinite NLL')
     loss.backward()
    local_metrics[0]+=numerator.detach();local_metrics[1]+=weights.sum();local_metrics[2]+=(mask*weights[:,None]).sum();local_metrics[3]+=float(x.numel())
   grad=torch.nn.utils.clip_grad_norm_(model.parameters(),plan['training']['grad_clip_norm'])
   if not torch.isfinite(grad):raise FloatingPointError('nonfinite gradient')
   opt.step();global_step+=1;dist.all_reduce(local_metrics);all_mothers+=int(local_metrics[1]);all_tokens+=int(local_metrics[2]);epoch_seen+=int(local_metrics[1])
   if rank==0 and (global_step%20==0 or args.mode=='smoke'):
    elapsed=time.monotonic()-started;remaining=max(0,((min(32,steps_per_epoch)*192 if args.mode=='smoke' else maxepochs*len(train))-all_mothers)/(all_mothers/elapsed)) if all_mothers else None
    event={'stage':'training','epoch':epoch,'update':global_step,'lr':lr,'mother_mean_nll':float(local_metrics[0]/local_metrics[1]),'grad_norm':float(grad),'processed_mothers':all_mothers,'true_nexttokens':all_tokens,'elapsed_seconds':elapsed,'effective_tokens_per_second':all_tokens/elapsed,'eta_training_seconds_linear':remaining,'micro_per_gpu':micro,'accumulation':accum,'no_exact_eta_guarantee':True}
    add_event(out,event);atomic(out/'PROGRESS.json',{'created_utc':now(),**event})
   if args.mode=='smoke' and global_step>=32:break
  if args.mode=='train':assert epoch_seen==len(train), 'every mother exactly once per epoch coverage'
  valid=validate(model,val,micro,rank,world,device,cats,512 if args.mode=='smoke' else None);better=valid['mother_mean_nll']<best
  if better:best=valid['mother_mean_nll']
  if valid['mother_mean_nll']<patience_best-plan['training']['validation_improvement_delta']:patience_best=valid['mother_mean_nll'];best_epoch=epoch
  state_hash=sync_hash(model,world)
  if state_hash==initial_hash:raise RuntimeError('parameters did not change')
  if rank==0:atomic(out/('VALIDATION_EPOCH%02d.json'%(epoch+1)),{'created_utc':now(),**valid,'state_sha256':state_hash,'best':better,'epoch_mothers':epoch_seen})
  generations=generation_report(model,data_root,vocab,16,rank,device,out,'epoch%02d'%(epoch+1))
  if rank==0:atomic(out/('GENERATION_EPOCH%02d.json'%(epoch+1)),generations)
  save_checkpoint(model,opt,out,global_step,epoch+1,plan,rank,world,valid,better);epochs_completed=epoch+1
  if args.mode=='smoke':break
  if epochs_completed>=plan['training']['minimum_epochs_before_early_stop'] and epoch-best_epoch>=plan['training']['early_stop_epoch_patience']:break
 if args.mode=='train':
  bestrec=read(out/'BEST.json');saved=torch.load(bestrec['checkpoint'],map_location='cpu');model.load_state_dict(saved['state_dict'],strict=True);model.to(device);sync_hash(model,world)
  test=MolecularViews(data_root,'test');heldout=validate(model,test,micro,rank,world,device,cats)
  final_generation=generation_report(model,data_root,vocab,64,rank,device,out,'final_best')
  if rank==0:
   atomic(out/'FINAL_TEST.json',{'created_utc':now(),**heldout,'selection_used_test':False,'selected_checkpoint':bestrec})
   atomic(out/'FINAL_GENERATION.json',final_generation)
   export=out/'stereolinkgpt_native_v1_best.pt';torch.save(cpu_tree(model.state_dict()),str(export));atomic(out/'MODEL_EXPORT.json',{'created_utc':now(),'weights':str(export),'sha256':sha256_file(export),'vocab_sha256':sha256_file(data_root/'VOCAB.json'),'codec_sha256':sha256_file(data_root/'code/codec_v2.py'),'architecture':vars(model.config),'model_name':plan['model_name'],'initialization_kind':'random_from_scratch','random_seed':plan['model']['initialization_seed'],'model_config_sha256':model_config_sha,'parameter_count':initialization['parameter_count'],'fresh_native_not_smoke_checkpoint':True,'FRAGPT_warmstart':False,'pretrained_checkpoint_reads':0,'initialization_record_sha256':sha256_file(out/'MODEL_INITIALIZATION.json'),'training_updates_total':global_step,'selected_model_updates':bestrec['step'],'best_checkpoint':bestrec,'activity_improvement_not_measured':True,'initial_validation_mother_mean_nll':baseline['mother_mean_nll'],'selected_validation_mother_mean_nll':bestrec['validation']['mother_mean_nll'],'validation_nll_change_from_initial':bestrec['validation']['mother_mean_nll']-baseline['mother_mean_nll'],'validation_improved_from_initial':bestrec['validation']['mother_mean_nll']<baseline['mother_mean_nll'],'initial_base_not_in_trained_epoch_checkpoint_candidates':True})
 if rank==0:
  complete={'created_utc':now(),'passed':True,'mode':args.mode,'model_name':plan['model_name'],'initialization_kind':'random_from_scratch','random_seed':plan['model']['initialization_seed'],'model_config_sha256':model_config_sha,'parameter_count':initialization['parameter_count'],'fresh_native_not_smoke_checkpoint':True,'FRAGPT_warmstart':False,'pretrained_checkpoint_reads':0,'updates':global_step,'epochs_completed':epochs_completed,'processed_mothers':all_mothers,'true_nexttokens':all_tokens,'micro_per_gpu':micro,'accumulation':accum,'three_gpu_only':True,'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated_bytes_local':torch.cuda.max_memory_allocated(device),'peak_cuda_reserved_bytes_local':torch.cuda.max_memory_reserved(device),'initial_state_sha256':initial_hash,'parameters_changed':True,'ddp_rank_hashes_equal':True,'no_activity_labels_or_docking':True,'no_exact_cuda_resume_claim':True}
  if args.mode=='smoke':complete['scope']='finite real-data distributed optimizer/validation/token-grammar/termination test; not activity proof; never reused as formal initialization'
  exclusive_json(out/('SMOKE_COMPLETED.json' if args.mode=='smoke' else 'TRAINING_COMPLETED.json'),complete);atomic(out/'PROGRESS.json',{'created_utc':now(),'stage':'completed',**complete})
 dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['smoke','train'],required=True);parser.add_argument('--data',required=True);parser.add_argument('--payload',required=True);parser.add_argument('--output',required=True);parser.add_argument('--micro',type=int,default=16);parser.add_argument('--plan-file',default='TRAINING_PLAN_NATIVE.json');args=parser.parse_args()
 try:train_main(args)
 except BaseException:
  if not CLAIMED:raise
  out=Path(args.output);out.mkdir(parents=True,exist_ok=True);rank=int(os.environ.get('RANK',-1));atomic(out/('FAILED_RANK'+str(rank)+'.json'),{'created_utc':now(),'traceback':traceback.format_exc(),'mode':args.mode,'job_id':os.environ.get('SLURM_JOB_ID')});raise
