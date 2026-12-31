import argparse,copy,json,math,os,sys,datetime,hashlib,concurrent.futures
from pathlib import Path
from .common import read,write_new,binding,verify,need,ROOT
from .common import digest


def prefix_rows(elites,tokenizer):
 from pyxis.codec.brics_codec import prefix_from_tokens
 out=[];seen_t=set();seen_c=set();excluded=[]
 for rank,row in enumerate(elites):
  try:
   pre=prefix_from_tokens(row["trajectory"]["tokens"],tokenizer)
   tup=tuple(pre["tokens"]);can=pre["canonical"]
   need(tup not in seen_t and can not in seen_c,"Duplicate prefix")
  except Exception as e:excluded.append({"elite_rank":rank,"reason":repr(e)});continue
  seen_t.add(tup);seen_c.add(can)
  out.append({**pre,"library_index":len(out),"tokens_sha256":digest(pre["tokens"]),"canonical_prefix":can,"mother":row["canonical"],
   "source_kind":"own_native_bootstrap_training","original_index":row["original_index"],"elite_rank":rank,
   "mother_score":row["score"],"mother_tokens":row["trajectory"]["tokens"]})
  if len(out)==12:break
 need(len(out)==12,"Own frozen bootstrap elite provides fewer than12 authentic distinct prefixes; nofallback or eval borrowing")
 return out,excluded

def build_one(item):
 row,plan,prep,adopt=item;t,s=row['target'],row['seed'];dest=Path(prep)/'assets'/t/str(s);dest.mkdir(parents=True,exist_ok=False)
 summ=row['train'];src=Path(summ['adapter']['path']).parent;actual=next(e for e in adopt['models'] if (e['arm'],e['target'],e['seed'])==(plan['arm'],t,s))
 need(actual['actual_exit']['actual_OS_exit'] is True and actual['actual_exit']['returncode']==0,'Actual completed training exit')
 for z in actual['files']:verify(z)
 need(summ==read(src/'summary.json') and summ['groups']==512 and summ['status']=='completed' and summ['arm']==plan['arm'],'Own complete arm source')
 init=read(src/'initialization.json');need(init['native_base']['sha256']==plan['native']['base_checkpoint']['sha256'] and init['initial_version']==0,'Fresh same native base')
 from pyxis.model.native_policy import NativeTokenizer
 from pyxis.codec.brics_codec import full
 from .features import featurize_smiles,contract,SCHEMA_SHA256,require_bound_identity
 from .selector import digest
 import numpy as np,joblib
 from sklearn.ensemble import ExtraTreesRegressor
 tok=NativeTokenizer(plan['native']['vocab']['path'])
 def rows(p):
  with Path(p).open() as f:
   for l in f:
    if l.strip():yield json.loads(l)
 def finite(z):return z.get('status')=='ok' and all(type(z.get(k)) in (int,float) and math.isfinite(z[k]) for k in ['docking_affinity','qed','sa_raw'])
 scores={z['smiles']:z for z in rows(src/'scores.jsonl') if finite(z)};eligible=[];seen=set();total=0
 for idx,z in enumerate(rows(src/'trajectories.jsonl')):
  total+=1;tr=z['trajectory'];rec=z['record'];key=rec.get('smiles')
  if not finite(rec) or not(rec['qed']>.5 and rec['sa_raw']<5) or tr['termination']!='eos' or key in seen:continue
  need(tr['source']=='direct_policy' and tr['prefix_length']==1 and tr['tokens'][-1]==tok.eos_token_id,'Own true EOS BOS training trace')
  need(key in scores and all(rec[k]==scores[key][k] for k in ['docking_affinity','qed','sa_raw']),'Own training score binding')
  seen.add(key);eligible.append({'original_index':idx,'trajectory':tr,'score':scores[key],'canonical':key})
 need(total==4096 and eligible,'Complete512x8 trace inventory')
 eligible.sort(key=lambda z:(z['score']['docking_affinity'],z['canonical']));elites=eligible[:math.ceil(.2*len(eligible))];prefixes,rejected=prefix_rows(elites,tok)
 source_scores=binding(src/'scores.jsonl');source_traj=binding(src/'trajectories.jsonl');source_summary=binding(src/'summary.json')
 metadata={'target':t,'seed':s,'source_version':summ['final_policy_version'],'registered_plan':binding(Path(prep)/'DRAFT_PLAN.json'),'bootstrap_summary':source_summary,'source_scores':source_scores,'source_trajectories':source_traj,'eligible_count':len(eligible),'elite_count':len(elites),'selection':'ceil20% strict qualified trueEOS firstcanonical,DS asc canonical tie','prefix_algorithm':'first12 own elite genuine token prefixes; 1..3 SEP boundaries','source_kind':'own_newtarget_training','old_labels_used':False,'smoke':False}
 write_new(dest/'prefixes.json',{'metadata':metadata,'rows':prefixes,'excluded_prefixes':rejected})
 X=[];y=[];keys=[]
 for key,rec in scores.items():
  require_bound_identity(key);info,x=featurize_smiles(key);need(info['status']=='ok' and info['canonical']==key,'Own score feature identity');X.append(x);y.append(rec['docking_affinity']);keys.append(key)
 need(len(keys)>=2 and len(keys)==len(set(keys)),'Predictor own unique labels');X=np.asarray(X,dtype=np.float32);y=np.asarray(y,dtype=np.float64)
 with (dest/'X.npy').open('xb') as f:np.save(f,X)
 with (dest/'y.npy').open('xb') as f:np.save(f,y)
 write_new(dest/'training_keys.json',keys);write_new(dest/'FIT_CLAIM.json',{'target':t,'seed':s,'fit_count':1,'source':'only own newtarget reward-arm successful training scores','new_oracle_calls':0})
 model=ExtraTreesRegressor(n_estimators=128,max_depth=20,min_samples_leaf=2,max_features=.3,random_state=0,n_jobs=1);model.fit(X,y);joblib.dump(model,dest/'predictor.joblib')
 pred={**binding(dest/'predictor.joblib'),'source_version':summ['final_policy_version'],'fit_count':1,'training_labels':len(keys),'X':binding(dest/'X.npy'),'y':binding(dest/'y.npy'),'keys':binding(dest/'training_keys.json'),'feature_schema_sha256':SCHEMA_SHA256,'feature_contract':contract()}
 config=copy.deepcopy(read(verify(plan['scoring'])));config['target']=t;config['target_geometry']=plan['geometries'][t];config['training'].update(method='pareto' if plan['arm']=='pareto' else 'hv_pareto',hv_stage_steps=0 if plan['arm']=='pareto' else 384);config['method_note']='Frozen own newtarget 512-group actor. Inference uses same historical deep MCTS scoring and own-training predictor/prefix recipe.';config['version_note']='Actual optimizer update/version retained after512 groups.'
 config['search'].update(widening_mode='score_visits',mean_max_alpha=.5,sibling_similarity_threshold=.8,max_n_repeat=5,max_split_depth=20,init_children=4,n_total_children=4,c_schedule=[.1,.2,.4,.6]);config['activity_utility']={'qed_threshold':.5,'sa_threshold':5.,'activity_scale':15.,'infeasible_offset':.05,'violation_weight':.5,'failed_reward':-2.}
 entry={'target':t,'seed':s,'search_seed':s,'origin':'completed_newtarget_own_training','reward_arm':plan['arm'],'actor':{**summ['adapter'],'version':summ['final_policy_version']},'source_version':summ['final_policy_version'],'source_training':source_summary,'training_directory':str(src),'static_prefix':{**binding(dest/'prefixes.json'),'metadata':metadata,'size':12},'predictor':pred,'config':config,'source_scores':source_scores,'source_trajectories':source_traj,'run_mode':'formal','actual_training_exit':actual['actual_exit']}
 write_new(dest/'COMPLETED.json',entry);return entry

def main():
 raise RuntimeError('Only registered campaign coordinator may call build_one; standalone entry disabled')
if __name__=='__main__':main()
