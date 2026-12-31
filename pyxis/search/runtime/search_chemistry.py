"""Separate partial-state geometry from completed true-scoring molecules."""
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
import math
from pyxis.codec.brics_codec import full,partial,partial_metadata
from .scoring import CoreScorer


def utility(record,cfg):
 q,s,scale,offset,w,failed=[float(cfg[k]) for k in ['qed_threshold','sa_threshold','activity_scale','infeasible_offset','violation_weight','failed_reward']]
 if not all(math.isfinite(x) for x in [q,s,scale,offset,w,failed]) or not (0<q<=1 and 1<s<10 and scale>0 and offset>0 and w>=0 and failed< -offset-2*w):
  raise ValueError("Invalid activity utility configuration")
 if record['status']!='ok':return failed
 a,rq,rs=[float(record[k]) for k in ['activity','qed','sa_raw']]
 if not all(math.isfinite(x) for x in [a,rq,rs]) or not (0<=rq<=1 and 1<=rs<=10):
  raise ValueError("Invalid raw score")
 if rq>q and rs<s:return min(1.,max(0.,a/scale))
 return -offset-w*(max(0.,(q-rq)/q)+max(0.,(rs-s)/(10-s)))
_FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False,useBondTypes=True,countSimulation=False)
def decode_state(sentence,ignored_clear_stereo=False):
 try:return full(sentence) if '[EOS]' in sentence.split() else partial(sentence)
 except (ValueError,IndexError,KeyError):return None,None
def score_decode(sentence,ignored_clear_stereo=False):
 if not isinstance(sentence,str) or '[EOS]' not in sentence.split():return None,None
 try:return full(sentence)
 except (ValueError,IndexError,KeyError):return None,None
def get_morgan_fingerprint(mol,radius=2,nbits=2048):
 if mol is None:return None
 copy=Chem.Mol(mol)
 for a in copy.GetAtoms():a.SetAtomMapNum(0)
 return _FP.GetFingerprint(copy)
def is_too_similar_to_children(new,children,threshold=.8):
 if new is None:return True
 return any(fp is not None and DataStructs.TanimotoSimilarity(new,fp)>=threshold for fp in children)
class UtilityScorer(CoreScorer):
 def __init__(self,config,*args,**kwargs):
  super().__init__(config,*args,**kwargs)
  self.utility_config=dict(config['activity_utility'])
  utility({'status':'failed'},self.utility_config)
  self.metadata['activity_utility']=self.utility_config
 def score(self,smiles):
  r=super().score(smiles);r['base_search_reward']=r['search_reward'];r['search_reward']=utility(r,self.utility_config);r['activity_utility']=self.utility_config
  return r
