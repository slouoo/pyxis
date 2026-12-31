"""Own-source frozen ExtraTrees inference; no label fitting or true scoring."""
import copy,time
from pathlib import Path
import numpy as np
from .scoring import sha
from .features import featurize_smiles,contract
class Predictor:
 def __init__(self,entry):
  import joblib
  p=entry['predictor']
  if sha(p['path'])!=p['sha256']:raise ValueError('Frozen predictor changed')
  self.model=joblib.load(p['path']);self.entry=copy.deepcopy(entry)
  self.identity={'target':entry['target'],'seed':entry['seed'],'source_version':entry['actor']['version'],'predictor':p,'feature_contract':contract()}
  if getattr(self.model,'n_features_in_',None)!=2057:raise ValueError('Predictor feature count mismatch')
  if self.model.n_jobs!=1:raise ValueError('Predictor must be single threaded')
  self.last_batch_stats={}
 def predict_candidates(self,smiles):
  start=time.perf_counter();rows=[];xs=[];indexes=[]
  for i,smi in enumerate(smiles):
   md,x=featurize_smiles(smi);rows.append(md)
   if x is not None:xs.append(x);indexes.append(i)
  if xs:
   values=self.model.predict(np.asarray(xs,dtype=np.float32))
   if len(values)!=len(xs) or not np.isfinite(values).all():raise ValueError('Predictor finite/count')
   for i,v in zip(indexes,values):rows[i]['predicted_docking_affinity']=float(v)
  for row in rows:
   if row['status']=='invalid':row['predicted_docking_affinity']=None
  self.last_batch_stats={'prediction_seconds':time.perf_counter()-start,'proposals':len(rows),'valid':len(indexes),'invalid':len(rows)-len(indexes),'unique_valid':len({rows[i]['canonical'] for i in indexes}),'duplicate_valid':len(indexes)-len({rows[i]['canonical'] for i in indexes}),'inference_n_jobs':1}
  return rows
class PredictorRegistry:
 def __init__(self):self.model=None;self.key=None;self.load_count=0;self.eviction_count=0;self.load_seconds=0.;self.cache_hit_count=0
 def for_source(self,job):
  e=job['asset_entry'];key=(e['predictor']['path'],e['predictor']['sha256'],e['target'],e['seed'])
  if self.key==key:self.cache_hit_count+=1
  else:
   t=time.perf_counter()
   if self.model is not None:self.eviction_count+=1
   self.model=Predictor(e);self.key=key;self.load_count+=1;self.load_seconds+=time.perf_counter()-t
  return self.model
 @property
 def loaded_count(self):return int(self.model is not None)
 def stats(self):return {k:getattr(self,k) for k in ('load_count','eviction_count','load_seconds','cache_hit_count')}
