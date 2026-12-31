"""Immutable D3 own-pool true-score EOS elite archives, no new oracle."""
import copy,json,math,os
from pathlib import Path
from .shared import connect,trace_rows
from pyxis.codec.brics_codec import full,prefix_from_tokens
from .selector import digest
from .scoring import sha,binding
def pool_identity(j):return {k:j[k] for k in ('phase','comparison_arm','target','seed','run','db','evaluation')}
def build_archive(job,metadata,static_rows,commits,cutoff,epoch,tokenizer):
 if [r['success_index'] for r in commits]!=list(range(1,cutoff+1)):raise ValueError('Missing/future first-score inventory')
 if len(static_rows)!=12:raise ValueError('Original static inventory')
 eligible=[];inspections=[]
 for item in commits:
  rec,tr=item['record'],item['trace'];ts=tr['tokens'];reason=None
  if rec['status']!='ok' or rec['smiles']!=item['key'] or digest(rec)!=item['record_sha256'] or digest(tr)!=item['trace_sha256']:raise ValueError('Atomic trace/raw record binding')
  if tokenizer.decode(ts)!=tr['sentence'] or full(tr['sentence'])[1]!=item['key']:raise ValueError('Full token chemistry mismatch')
  if not(rec['qed']>.5 and rec['sa_raw']<5):reason='infeasible'
  elif ts[-1]!=tokenizer.eos_token_id or ts.count(tokenizer.eos_token_id)!=1:reason='not_authentic_final_EOS'
  elif tr['at_length_cap']:reason='length_cap'
  inspections.append({'success_index':item['success_index'],'canonical':item['key'],'stage':'eligibility','reason':reason})
  if reason is None:eligible.append(item)
 eligible.sort(key=lambda r:(r['record']['docking_affinity'],r['key']))
 chosen=[];seen_tokens=set();seen_chem=set()
 for rank,item in enumerate(eligible):
  reason=None;row=None
  try:
   row=prefix_from_tokens(item['trace']['tokens'],tokenizer);row['canonical_prefix']=row['canonical']
   if tuple(row['tokens']) in seen_tokens or row['canonical_prefix'] in seen_chem:reason='duplicate_prefix'
  except (ValueError,IndexError,KeyError) as e:reason='prefix_parser:'+str(e)
  inspection={'success_index':item['success_index'],'canonical':item['key'],'rank':rank,'stage':'prefix','reason':reason}
  if reason is None:
   row={**row,'schema_version':1,'target':job['target'],'seed':job['seed'],'library_index':len(chosen),'source_kind':'online_current_pool',
    'mother':{'canonical':item['key'],'score':copy.deepcopy(item['record']),'online_rank':rank},
    'source':{'pool_identity':pool_identity(job),'db':job['db'],'archive_cutoff':cutoff,'success_index':item['success_index'],'owner':item['owner'],'trace_sha256':item['trace_sha256'],'record_sha256':item['record_sha256']}}
   row['tokens_sha256']=digest(row['tokens']);row.setdefault('max_steps',10)
   chosen.append(row);seen_tokens.add(tuple(row['tokens']));seen_chem.add(row['canonical_prefix']);inspection['library_index']=row['library_index']
  inspections.append(inspection)
  if len(chosen)==12:break
 online=len(chosen)
 for row in static_rows:
  if len(chosen)==12:break
  if tuple(row['tokens']) in seen_tokens or row['canonical_prefix'] in seen_chem:continue
  x=copy.deepcopy(row);x.update(library_index=len(chosen),source_kind='static_training_fallback',static_library_index=row['library_index'],static_row_sha256=digest(row))
  chosen.append(x);seen_tokens.add(tuple(x['tokens']));seen_chem.add(x['canonical_prefix'])
 if len(chosen)!=12:raise ValueError('Cannot supplement own twelve-prefix inventory')
 md=copy.deepcopy(metadata);md.update(cutoff=cutoff,epoch=epoch,pool_identity=pool_identity(job))
 return {'schema_version':1,'kind':'D3_own_pool_prefix_archive','pool_identity':pool_identity(job),'cutoff':cutoff,'epoch':epoch,'metadata':md,
  'rows':chosen,'inspections':inspections,'counts':{'successful_first_traces':len(commits),'eligible_mothers':len(eligible),'online_prefixes':online,'static_fallback_prefixes':12-online},
  'first_commit_inventory_sha256':digest(commits),'static_rows_sha256':digest(static_rows)}
def ensure_archives(job,tokenizer,metadata,rows,cuts):
 c=connect(job['db'])
 try:
  c.execute('BEGIN');success=c.execute('SELECT docking_successes FROM stats').fetchone()[0];c.execute('COMMIT')
  reached=[x for x in cuts if x<=success];latest=None
  for cutoff in reached:
   directory=Path(job['evaluation'])/'online_archives';directory.mkdir(exist_ok=True)
   p=directory/('cutoff_%04d.json'%cutoff);epoch=cuts.index(cutoff)+1
   if not p.exists():
    c.execute('BEGIN');commits=trace_rows(c,cutoff);c.execute('COMMIT')
    doc=build_archive(job,metadata,rows,commits,cutoff,epoch,tokenizer)
    with p.open('x') as f:json.dump(doc,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
   latest={'path':str(p.resolve()),'sha256':sha(p),'cutoff':cutoff,'epoch':epoch}
   read_archive(latest,job)
  return latest
 finally:c.close()
def read_archive(ref,job):
 p=Path(job['evaluation'])/'online_archives'/('cutoff_%04d.json'%ref['cutoff'])
 if p.resolve()!=Path(ref['path']).resolve() or sha(p)!=ref['sha256'] or ref['cutoff'] not in job['archive_cutoffs'] or ref['epoch']!=job['archive_cutoffs'].index(ref['cutoff'])+1:raise ValueError('Archive binding/cutoff changed')
 doc=json.loads(p.read_text())
 if doc['pool_identity']!=pool_identity(job) or doc['cutoff']!=ref['cutoff'] or doc['epoch']!=ref['epoch'] or len(doc['rows'])!=12:raise ValueError('Cross-pool/future archive')
 md=copy.deepcopy(doc['metadata']);md['online_archive']=copy.deepcopy(ref)
 return md,copy.deepcopy(doc['rows'])
