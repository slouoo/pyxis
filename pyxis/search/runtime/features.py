"""Identity-only admission gate; accepted features retain frozen R1 mathematics."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem import QED,rdFingerprintGenerator
from pyxis.docking import sascorer
SA_SOURCE = Path(sascorer.__file__).resolve()
SA_DATA = sascorer.FRAGMENT_SCORES
SCHEMA={'version':'R1_features_v1','count':2057,'dtype':'float32','fingerprint':{'name':'Morgan','radius':2,'fpSize':2048,'includeChirality':True,'useBondTypes':True,'countSimulation':False},
 'continuous_order':['MW','ALOGP','HBA','HBD','PSA','ROTB','AROM','QED','SA_raw'],'qualification_dtype':'float64',
 'canonical':'MolToSmiles canonical=True isomericSmiles=True; no tautomer/salt/stereo merging','QED':'RDKit default QED.qed with QED.properties','SA':'frozen runtime/sascorer.calculateScore'}
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
SCHEMA_SHA256=digest(SCHEMA)
_MORGAN=rdFingerprintGenerator.GetMorganGenerator(**{k:v for k,v in SCHEMA['fingerprint'].items() if k!='name'})
def canonical_validity(smiles):
 if smiles is None or smiles=='':return None,None,'empty_input'
 if not isinstance(smiles,str):raise TypeError('R1 SMILES must be a string or None')
 mol=Chem.MolFromSmiles(smiles)
 if mol is None:return None,None,'unparseable_smiles'
 if mol.GetNumAtoms()==0:return None,None,'empty_molecule'
 if any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):return None,None,'dummy_atom'
 canonical=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
 canonical_mol=Chem.MolFromSmiles(canonical)
 if canonical_mol is None:raise ValueError('Canonical SMILES unexpectedly failed to parse')
 return canonical,canonical_mol,None
def _frozen_featurize(smiles):
 canonical,mol,reason=canonical_validity(smiles)
 if reason is not None:
  return {'status':'invalid','canonical':None,'qed':None,'sa_raw':None,'invalid_reason':reason,'feature_sha256':None},None
 p=QED.properties(mol);q=float(QED.qed(mol,qedProperties=p));sa=float(sascorer.calculateScore(mol))
 props=np.asarray([p.MW,p.ALOGP,p.HBA,p.HBD,p.PSA,p.ROTB,p.AROM,q,sa],dtype=np.float64)
 if not np.isfinite(props).all():raise ValueError('Nonfinite R1 descriptors')
 bits=np.zeros(2048,dtype=np.uint8);DataStructs.ConvertToNumpyArray(_MORGAN.GetFingerprint(mol),bits)
 x=np.empty(2057,dtype=np.float32);x[:2048]=bits;x[2048:]=props
 if not np.isfinite(x).all():raise ValueError('Nonfinite R1 float32 features')
 return {'status':'ok','canonical':canonical,'qed':q,'sa_raw':sa,'invalid_reason':None,
 'properties_float64':props.tolist(),'feature_sha256':hashlib.sha256(x.tobytes(order='C')).hexdigest()},x
def contract():
 import importlib.metadata
 return {'schema':SCHEMA,'schema_sha256':SCHEMA_SHA256,'feature_source':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)},
 'SA_source':{'path':str(SA_SOURCE),'sha256':sha(SA_SOURCE)},'SA_data':{'path':str(SA_DATA),'sha256':sha(SA_DATA)},
 'QED_source':{'path':str(Path(QED.__file__).resolve()),'sha256':sha(QED.__file__)},
 'packages':{n:importlib.metadata.version(n) for n in ('numpy','rdkit','scikit-learn','scipy','joblib')}}

from .identity_gate import IdentityError,smiles_to_stable_identity

def require_bound_identity(smiles):
 canonical=smiles_to_stable_identity(smiles)
 if canonical!=smiles:raise IdentityError("noncanonical_bound_score_identity")
 return canonical

def featurize_smiles(smiles):
 try:canonical=smiles_to_stable_identity(smiles)
 except IdentityError as error:
  return {'status':'invalid','canonical':None,'qed':None,'sa_raw':None,'invalid_reason':'unsafe_identity:'+str(error),'feature_sha256':None},None
 metadata,array=_frozen_featurize(canonical)
 if metadata['status']!='ok' or metadata['canonical']!=canonical:
  raise IdentityError('frozen_feature_fixedpoint_disagreement')
 return metadata,array

def validate_successful_trace(trajectory,record,tokenizer):
 """Successful records fail closed; they cannot be silently excluded as elites."""
 if record.get('status')!='ok':return
 if trajectory.get('termination')!='eos':raise IdentityError('successful_trace_not_true_EOS')
 key=require_bound_identity(record.get('smiles'))
 from pyxis.codec.brics_codec import full
 sentence=tokenizer.decode(trajectory['tokens'])
 _,canonical=full(sentence)
 if canonical!=key or sentence!=trajectory['sentence']:
  raise IdentityError('successful_trace_scored_graph_disagreement')
