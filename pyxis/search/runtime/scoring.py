"""Stereochemistry-preserving real docking, per-attempt immutable evidence.
No stereoisomer enumeration. Input-specified tetrahedral/E-Z constraints must
match coordinate-only reassignment after embedding, conversion and pose search.
"""
import argparse,copy,hashlib,json,math,os,signal,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from pyxis.config import MORL_ROOT as ROOT, QVINA
from pyxis.model.morl.scoring import CoreScorer as OriginalScorer
from .identity_gate import IdentityError,smiles_to_stable_identity,graph_to_smiles

def digest(x):
 return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def binding(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def write_new(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def canonical_identity(smiles):
 try:s=smiles_to_stable_identity(smiles)
 except IdentityError as error:
  return {'valid':False,'canonical':None,'connectivity_canonical':None,'score_key':'INVALID:'+str(smiles),'invalid_reason':'unsafe_identity:'+str(error)}
 m=Chem.MolFromSmiles(s)
 c=Chem.MolToSmiles(m,canonical=True,isomericSmiles=False)
 return {'valid':True,'canonical':s,'connectivity_canonical':c,'score_key':s}
def _heavy(m):return Chem.RemoveHs(Chem.Mol(m))
def _bond_constraint(b):
 st=b.GetStereo()
 if st in (Chem.BondStereo.STEREOZ,Chem.BondStereo.STEREOCIS):return 'same'
 if st in (Chem.BondStereo.STEREOE,Chem.BondStereo.STEREOTRANS):return 'opposite'
 return None
def specified_constraints(m):
 m=_heavy(m);Chem.AssignStereochemistry(m,cleanIt=True,force=True)
 atoms=[{'atom':a.GetIdx(),'tag':int(a.GetChiralTag()),'cip':a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else None}
   for a in m.GetAtoms() if a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED]
 bonds=[]
 for b in m.GetBonds():
  relation=_bond_constraint(b)
  if relation:
   refs=list(b.GetStereoAtoms())
   if len(refs)!=2:raise ValueError('Specified double stereo lacks two references')
   bonds.append({'bond':b.GetIdx(),'begin':b.GetBeginAtomIdx(),'end':b.GetEndAtomIdx(),'reference_atoms':refs,'relation':relation})
 return {'atoms':atoms,'bonds':bonds}
def coordinate_stereo_check(reference,positions,label):
 """Only preserved graph and measured coordinates determine realized stereo."""
 ref=_heavy(reference);n=ref.GetNumAtoms();xyz=np.asarray(positions,dtype=float)
 if xyz.shape!=(n,3) or not np.isfinite(xyz).all():raise ValueError('Invalid mapped heavy coordinates')
 actual=Chem.Mol(ref);Chem.RemoveStereochemistry(actual);actual.RemoveAllConformers()
 conf=Chem.Conformer(n);conf.Set3D(True)
 for i,v in enumerate(xyz):conf.SetAtomPosition(i,[float(x) for x in v])
 actual.AddConformer(conf,assignId=True)
 Chem.AssignStereochemistryFrom3D(actual,confId=0,replaceExistingTags=True)
 Chem.AssignStereochemistry(actual,cleanIt=True,force=True)
 required=specified_constraints(ref);checks=[]
 for r in required['atoms']:
  a=actual.GetAtomWithIdx(r['atom']);ok=int(a.GetChiralTag())==r['tag']
  checks.append({'kind':'tetrahedral','atom':r['atom'],'expected_tag':r['tag'],'actual_tag':int(a.GetChiralTag()),
   'expected_cip':r['cip'],'actual_cip':a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else None,'passed':ok})
 for r in required['bonds']:
  a,b=r['begin'],r['end'];u,v=r['reference_atoms'];axis=xyz[b]-xyz[a];norm=float(np.linalg.norm(axis))
  if norm<1e-6:raise ValueError('Degenerate stereo bond coordinates')
  axis=axis/norm;l=xyz[u]-xyz[a];q=xyz[v]-xyz[b]
  l=l-float(np.dot(l,axis))*axis;q=q-float(np.dot(q,axis))*axis
  den=float(np.linalg.norm(l)*np.linalg.norm(q))
  cos=None if den<1e-8 else float(np.dot(l,q)/den)
  relation=None if cos is None or abs(cos)<1e-4 else 'same' if cos>0 else 'opposite'
  checks.append({'kind':'double_bond',**r,'actual_relation':relation,'projection_cosine':cos,'passed':relation==r['relation']})
 if not all(r['passed'] for r in checks):raise ValueError('Specified stereo-coordinate mismatch at '+label)
 realized=graph_to_smiles(actual)
 potential=Chem.FindPotentialStereo(ref)
 return {'label':label,'passed':True,'specified_constraints':required,'checks':checks,
  'realized_isomeric_smiles':realized,'input_unspecified_potential_stereo':sum(str(x.specified)=='Unspecified' for x in potential),
  'from_coordinates_only':True,'unknown_input_was_not_enumerated':True}
ELEMENTS={'A':6,'C':6,'N':7,'NA':7,'NS':7,'O':8,'OA':8,'OS':8,'S':16,'SA':16,'P':15,'F':9,'Cl':17,'CL':17,
 'Br':35,'BR':35,'I':53,'H':1,'HD':1,'HS':1,'Si':14,'B':5}
def pdbqt_atoms(text):
 out=[]
 for line in text.splitlines():
  if not line.startswith(('ATOM','HETATM')):continue
  t=line.split()[-1]
  if t not in ELEMENTS:raise ValueError('Unknown PDBQT atom type '+t)
  out.append({'serial':int(line[6:11]),'atomic_number':ELEMENTS[t],'xyz':[float(line[30:38]),float(line[38:46]),float(line[46:54])],'type':t})
 if not out or len({a['serial'] for a in out})!=len(out):raise ValueError('Empty/duplicate PDBQT serials')
 return out
def map_conversion(mol,pdbqt_text,tolerance=.003):
 ref=_heavy(mol);xyz=np.asarray(ref.GetConformer().GetPositions());atoms=[a for a in pdbqt_atoms(pdbqt_text) if a['atomic_number']>1]
 if len(atoms)!=ref.GetNumAtoms():raise ValueError('Conversion changed heavy atom inventory')
 used=set();mapping=[]
 for a in ref.GetAtoms():
  i=a.GetIdx();matches=[p for p in atoms if p['serial'] not in used and p['atomic_number']==a.GetAtomicNum() and float(np.linalg.norm(xyz[i]-np.asarray(p['xyz'])))<=tolerance]
  if len(matches)!=1:raise ValueError('No unique coordinate/element heavy atom mapping')
  p=matches[0];used.add(p['serial']);mapping.append({'input_atom':i,'pdbqt_serial':p['serial'],'atomic_number':a.GetAtomicNum(),'conversion_distance':float(np.linalg.norm(xyz[i]-np.asarray(p['xyz'])))})
 converted={a['serial']:a for a in atoms}
 proof=coordinate_stereo_check(ref,[converted[r['pdbqt_serial']]['xyz'] for r in mapping],'pdbqt_conversion')
 return mapping,proof
def first_pose(text):
 lines=text.splitlines();models=[i for i,x in enumerate(lines) if x.startswith('MODEL')]
 if models:
  start=models[0];end=next((i+1 for i in range(start+1,len(lines)) if lines[i].startswith('ENDMDL')),len(lines));out='\n'.join(lines[start:end])+'\n'
 else:out=text
 atoms=pdbqt_atoms(out)
 affinities=[float(x.split()[3]) for x in out.splitlines() if x.startswith('REMARK VINA RESULT:')]
 if len(affinities)!=1:raise ValueError('MODEL1 must bind one VINA affinity')
 return out,atoms,affinities[0]
def audit_artifact(path):
 md=json.loads(Path(path).read_text())
 for name in ('receptor','qvina','geometry_manifest'):
  if name in md and binding(md[name]['path'])!=md[name]:raise ValueError('Scoring dependency/geometry manifest changed '+name)
 for b in md.get('files',{}).values():
  if binding(b['path'])!=b:raise ValueError('Scoring artifact hash changed')
 for stage,info in md.get('stages',{}).items():
  if binding(info['stdout']['path'])!=info['stdout']:raise ValueError('Stage stdout changed '+stage)
  if md['status']=='ok' and (info['timed_out'] or info['returncode']!=0):raise ValueError('Successful score has failed stage '+stage)
 if md['status']!='ok':return {'status':md['status'],'attempt_failed':True}
 safe_input=smiles_to_stable_identity(md['input_isomeric_smiles'])
 if safe_input!=md['input_isomeric_smiles']:raise IdentityError('artifact_input_not_stable_canonical')
 ref=Chem.MolFromSmiles(safe_input)
 mol=Chem.MolFromMolFile(md['files']['input_mol']['path'],removeHs=False)
 if mol is None:raise ValueError('Saved 3D MOL unreadable')
 # Same canonical parse/serialized Mol preserve heavy order; compare graph atom inventory and bonds.
 heavy=_heavy(mol)
 if [(a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsotope()) for a in heavy.GetAtoms()]!=[(a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsotope()) for a in ref.GetAtoms()]:raise ValueError('Input heavy atom order/charge/isotope changed')
 def bond_inventory(m):return sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),str(b.GetBondType())) for b in m.GetBonds())
 if bond_inventory(heavy)!=bond_inventory(ref):raise ValueError('Input bond graph changed')
 emb=coordinate_stereo_check(ref,heavy.GetConformer().GetPositions(),'rdkit_embed_uff')
 mapping,converted=map_conversion(mol,Path(md['files']['ligand_pdbqt']['path']).read_text())
 if mapping!=md['mapping']:raise ValueError('Independent conversion mapping changed')
 pose_text,poseatoms,affinity=first_pose(Path(md['files']['dock_pdbqt']['path']).read_text())
 if Path(md['files']['model1']['path']).read_text()!=pose_text:raise ValueError('Saved MODEL1 differs from docking output')
 stdout=Path(md['stages']['dock']['stdout']['path']).read_text();rows=[];started=False
 for line in stdout.splitlines():
  if line.startswith('-----+'):started=True;continue
  if started:
   parts=line.strip().split()
   if parts and parts[0].isdigit():rows.append(float(parts[1]))
   elif rows:break
 if not rows or not math.isclose(rows[0],affinity,abs_tol=.0011):raise ValueError('Independent stdout first affinity differs from MODEL1')
 pose={a['serial']:a for a in poseatoms if a['atomic_number']>1}
 if set(pose)!={r['pdbqt_serial'] for r in mapping}:raise ValueError('Docked heavy atom serial inventory changed')
 for r in mapping:
  if pose[r['pdbqt_serial']]['atomic_number']!=r['atomic_number']:raise ValueError('Docked atom element changed')
 dock=coordinate_stereo_check(ref,[pose[r['pdbqt_serial']]['xyz'] for r in mapping],'qvina_model1')
 if not math.isclose(affinity,md['docking_affinity'],abs_tol=.0011):raise ValueError('Pose-score affinity mismatch')
 return {'status':'ok','input_isomeric_smiles':md['input_isomeric_smiles'],'embedding':emb,'conversion':converted,'docked_pose':dock,'affinity':affinity,'artifact':binding(path)}
def _gen(smi,dest):
 smi=smiles_to_stable_identity(smi)
 m=Chem.MolFromSmiles(smi)
 if m is None:raise ValueError('Invalid input')
 m=Chem.AddHs(m);params=AllChem.ETKDGv3();params.randomSeed=0xF00D;params.enforceChirality=True
 status=AllChem.EmbedMolecule(m,params)
 fallback=status!=0
 if fallback:status=AllChem.EmbedMolecule(m,randomSeed=0xF00D,useRandomCoords=True,enforceChirality=True)
 if status!=0:raise ValueError('RDKit embedding failed')
 uff=None
 try:uff=int(AllChem.UFFOptimizeMolecule(m,maxIters=200))
 except Exception as e:uff='exception:'+repr(e)
 heavy=_heavy(m);proof=coordinate_stereo_check(Chem.MolFromSmiles(smi),heavy.GetConformer().GetPositions(),'rdkit_embed_uff')
 Chem.MolToMolFile(m,str(dest))
 write_new(Path(dest).with_suffix('.geometry.json'),{'embedding_fallback':fallback,'uff_result':uff,'stereo_check':proof})
def _convert(source,dest):
 from openbabel import pybel
 ms=list(pybel.readfile('mol',str(source)))
 if len(ms)!=1:raise ValueError('Conversion requires one molecule')
 ms[0].write('pdbqt',str(dest),overwrite=False)
class EvidenceDocking:
 def __init__(self,config,artifact_dir):
  from pyxis.docking.docking_utils import DockingVina
  self.backend=DockingVina('parp1' if 'target_geometry' in config else config['target']);self.config=copy.deepcopy(config);self.directory=Path(artifact_dir)
  if 'target_geometry' in config:
   g=config['target_geometry'];self.backend.receptor_file=g['receptor_file'];self.backend.box_center=tuple(g['box_center']);self.backend.box_size=tuple(g['box_size'])
  self.last_manifest=None;self.attempts=0
 def _stage(self,cmd,timeout,out,tag):
  started=time.monotonic();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
  timed=False
  try:stdout,_=p.communicate(timeout=timeout)
  except subprocess.TimeoutExpired:
   timed=True
   try:os.killpg(p.pid,signal.SIGTERM);stdout,_=p.communicate(timeout=3)
   except Exception:
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    stdout,_=p.communicate()
  with (out/(tag+'.stdout')).open('x') as f:f.write(stdout)
  info={'command':cmd,'timeout_seconds':timeout,'timed_out':timed,'returncode':p.returncode,'elapsed_seconds':time.monotonic()-started,'stdout':binding(out/(tag+'.stdout'))}
  write_new(out/(tag+'.EXIT.json'),info)
  if timed:raise TimeoutError(tag+' timeout')
  if p.returncode:raise RuntimeError(tag+' exited '+str(p.returncode)+': '+stdout[-500:])
  return stdout,info
 def predict(self,smiles_list):
  if len(smiles_list)!=1:raise ValueError('EvidenceDocking scores one transaction at a time')
  return [self.predict_one(smiles_list[0])]
 def predict_one(self,smi):
  smi=smiles_to_stable_identity(smi)
  key=hashlib.sha256(smi.encode()).hexdigest();out=self.directory/key;out.mkdir(parents=True,exist_ok=False)
  self.attempts+=1;self.last_manifest=out/'MANIFEST.json'
  md={'schema_version':1,'input_isomeric_smiles':smi,'connectivity_canonical':canonical_identity(smi)['connectivity_canonical'],
    'specified_input':specified_constraints(Chem.MolFromSmiles(smi)),'score_protocol':copy.deepcopy(self.config),'created_unix':time.time(),
    'stereoisomer_enumeration':False,'files':{},'stages':{},'status':'running','artifact_directory':str(out.resolve())}
  write_new(out/'INPUT.json',md);mol=out/'input.mol';pdb=out/'ligand.pdbqt';dock=out/'dock.pdbqt'
  stage='gen3d'
  try:
   _,md['stages']['gen3d']=self._stage([sys.executable,'-m','pyxis.search.runtime.scoring','chem_gen',smi,str(mol)],self.config['timeout_gen3d'],out,'gen3d')
   md['files']['input_mol']=binding(mol);md['files']['geometry']=binding(mol.with_suffix('.geometry.json'))
   stage='convert'
   _,md['stages']['convert']=self._stage([sys.executable,'-m','pyxis.search.runtime.scoring','chem_convert',str(mol),str(pdb)],self.config.get('timeout_conversion',30),out,'convert')
   md['files']['ligand_pdbqt']=binding(pdb)
   source=Chem.MolFromMolFile(str(mol),removeHs=False)
   mapping,proof=map_conversion(source,pdb.read_text());md['mapping']=mapping;md['conversion_stereo_check']=proof
   stage='dock';b=self.backend
   command=[b.vina_program,'--receptor',b.receptor_file,'--ligand',str(pdb),'--out',str(dock)]
   for axis,number in zip('xyz',b.box_center):command += ['--center_'+axis,str(number)]
   for axis,number in zip('xyz',b.box_size):command += ['--size_'+axis,str(number)]
   command+=['--cpu',str(self.config['docking_cpu']),'--num_modes','10','--exhaustiveness',str(self.config.get('docking_exhaustiveness',1)),'--seed',str(self.config.get('docking_seed',42))]
   stdout,md['stages']['dock']=self._stage(command,self.config['timeout_dock'],out,'dock')
   md['files']['dock_pdbqt']=binding(dock);pose,atoms,affinity=first_pose(dock.read_text())
   if not math.isfinite(affinity) or affinity>0:raise ValueError('QVina nonfinite/failure affinity')
   serial={a['serial']:a for a in atoms if a['atomic_number']>1}
   if set(serial)!={r['pdbqt_serial'] for r in mapping}:raise ValueError('Docked heavy atom inventory changed')
   for r in mapping:
    if serial[r['pdbqt_serial']]['atomic_number']!=r['atomic_number']:raise ValueError('Docked heavy atom element changed')
   md['docked_stereo_check']=coordinate_stereo_check(Chem.MolFromSmiles(smi),[serial[r['pdbqt_serial']]['xyz'] for r in mapping],'qvina_model1')
   # Original QVina stdout table first row must agree with the scored MODEL1.
   table=[];active=False
   for line in stdout.splitlines():
    if line.startswith('-----+'):active=True;continue
    if active:
     parts=line.strip().split()
     if parts and parts[0].isdigit():table.append(float(parts[1]))
     elif table:break
   if not table or not math.isclose(table[0],affinity,abs_tol=.0011):raise ValueError('Original first score and MODEL1 mismatch')
   with (out/'model1.pdbqt').open('x') as f:f.write(pose)
   md['files']['model1']=binding(out/'model1.pdbqt');md['docking_affinity']=affinity;md['status']='ok'
   md['receptor']=binding(b.receptor_file);md['qvina']=binding(b.vina_program)
   write_new(out/'GEOMETRY_MANIFEST.json',md)
   proof=audit_artifact(out/'GEOMETRY_MANIFEST.json')
   md['independent_geometry_audit']=proof
   md['geometry_manifest']=binding(out/'GEOMETRY_MANIFEST.json')
   write_new(self.last_manifest,md)
   return affinity
  except BaseException as e:
   md['status']='failed';md['failure_stage']=stage;md['error_type']=type(e).__name__;md['error']=str(e)
   for name,p in [('input_mol',mol),('ligand_pdbqt',pdb),('dock_pdbqt',dock)]:
    if p.exists():md['files'][name]=binding(p)
   for log in out.glob('*.stdout'):md['files'][log.name]=binding(log)
   for ex in out.glob('*.EXIT.json'):md['files'][ex.name]=binding(ex)
   if not self.last_manifest.exists():write_new(self.last_manifest,md)
   raise
 def close(self):
  # Only backend-created empty temp scratch belongs to this scorer.
  p=Path(self.backend.temp_dir)
  try:p.rmdir()
  except OSError:pass
class CoreScorer(OriginalScorer):
 def __init__(self,config,log_path=None,predictor=None,max_docking_calls=None,artifact_dir=None):
  super().__init__(config,None,(object() if predictor is None and 'target_geometry' in config else predictor),max_docking_calls)
  self.predictor=predictor
  if 'target_geometry' in config:
   self.metadata.update(receptor_sha256=sha(config['target_geometry']['receptor_file']),qvina_sha256=sha(QVINA),target_geometry=config['target_geometry'])
  self.final_log=Path(log_path) if log_path else None
  self.artifact_dir=Path(artifact_dir or (Path(log_path).parent/'scoring_artifacts' if log_path else ROOT/'output'/'d3_scoring_artifacts'))
  self.metadata.update(stereo_identity='isomeric_canonical',preserve_specified_stereo=True,coordinate_stereo_checks=True,
    stereoisomer_enumeration=False,conformer_backend='rdkit_etkdgv3_seed_0xF00D',conversion_backend='pybel_isolated',timeout_conversion=config.get('timeout_conversion',30))
 def _predictor(self):
  if self.predictor is None:self.predictor=EvidenceDocking(self.config,self.artifact_dir)
  return self.predictor
 def score(self,smiles):
  ident=canonical_identity(smiles)
  if not ident['valid']:
   key=ident['score_key'];self.stats['requests']+=1;self.stats['invalid_smiles_requests']+=1
   if key in self.cache:
    self.stats['cache_hits']+=1;return copy.deepcopy(self.cache[key])
   record={'smiles':None,'input_smiles':smiles,'status':'invalid','activity':None,'docking_affinity':None,
    'qed':None,'sa_raw':None,'sa_desirability':None,'objectives':None,'search_reward':-1.0,
    'error':ident['invalid_reason'],'invalid_reason':ident['invalid_reason'],'elapsed_seconds':0.,
    'connectivity_canonical':None,'stereo_identity_preserved':False}
   self.cache[key]=copy.deepcopy(record);return record
  # Full chemical identity only, never silently split salts or strip stereochemistry.
  input_value=smiles if ident['valid'] else None
  key=ident['canonical'] if ident['valid'] else 'INVALID:'+str(input_value)
  before=self.stats['docking_calls'];record=super().score(input_value)
  record['connectivity_canonical']=ident['connectivity_canonical'];record['stereo_identity_preserved']=True
  if self.stats['docking_calls']>before and isinstance(self.predictor,EvidenceDocking):
   if self.predictor.last_manifest is None:raise RuntimeError('Attempt lacks mandatory 3D manifest')
   record['scoring_artifact']=binding(self.predictor.last_manifest)
   md=json.loads(self.predictor.last_manifest.read_text())
   record['coordinate_stereo_verified']=md['status']=='ok'
   record['realized_isomeric_smiles']=md.get('docked_stereo_check',{}).get('realized_isomeric_smiles')
   if record['status']=='ok' and md['status']!='ok':raise RuntimeError('Successful scoring lacks stereo/geometry proof')
  elif key in self.cache and self.stats['docking_calls']==before:
   old=self.cache[key]
   for k in ('scoring_artifact','coordinate_stereo_verified','realized_isomeric_smiles'):
    if k in old:record[k]=copy.deepcopy(old[k])
  self.cache[key]=copy.deepcopy(record)
  if self.final_log and self.stats['docking_calls']>before:
   from pyxis.model.morl.common import append_json
   append_json(self.final_log,record)
  return record
 def close(self):
  if isinstance(self.predictor,EvidenceDocking):self.predictor.close()
class BatchScorer:
 """Parent-owned unique cache/budget; up to eight isolated real scoring children."""
 def __init__(self,config,output,max_docking_calls=None,workers=8):
  self.config=copy.deepcopy(config);self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
  self.max_docking_calls=max_docking_calls;self.workers=workers;self.cache={};self.executor=ThreadPoolExecutor(max_workers=workers)
  self.stats={'requests':0,'cache_hits':0,'docking_calls':0,'docking_successes':0,'valid_smiles_requests':0,'invalid_smiles_requests':0,'budget_blocked_requests':0}
 def _one(self,smi):
  core=CoreScorer(self.config,artifact_dir=self.output/'scoring_artifacts')
  try:return core.score(smi)
  finally:core.close()
 def score_batch(self,smiles):
  unique={};keys=[];cached=[]
  for smi in smiles:
   ident=canonical_identity(smi);valid=ident['valid'];key=ident['score_key'];keys.append(key)
   self.stats['requests']+=1;self.stats['valid_smiles_requests' if valid else 'invalid_smiles_requests']+=1
   hit=key in self.cache or key in unique;cached.append(hit)
   if hit:self.stats['cache_hits']+=1;continue
   if valid:
    if self.max_docking_calls is not None and self.stats['docking_calls']>=self.max_docking_calls:
     self.stats['budget_blocked_requests']+=1;raise RuntimeError('Batch oracle budget exhausted; preserve actual attempts')
    self.stats['docking_calls']+=1
   unique[key]=self.executor.submit(self._one,ident['canonical'] if valid else smi)
  for key,future in unique.items():
   rec=future.result();self.cache[key]=copy.deepcopy(rec)
   if rec['status']=='ok':self.stats['docking_successes']+=1
   from pyxis.model.morl.common import append_json
   append_json(self.output/'scores.jsonl',rec)
  return [copy.deepcopy(self.cache[k]) for k in keys]
 def records(self):return [copy.deepcopy(x) for x in self.cache.values()]
 def close(self):self.executor.shutdown(wait=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['chem_gen','chem_convert']);p.add_argument('source');p.add_argument('dest');a=p.parse_args()
 if a.mode=='chem_gen':_gen(a.source,Path(a.dest))
 else:_convert(Path(a.source),Path(a.dest))
if __name__=='__main__':main()
