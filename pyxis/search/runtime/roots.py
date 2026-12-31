"""D3 own bootstrap/online prefixes, immutable exact root prompts."""
import copy,json
from pathlib import Path
from .selector import digest,ROOT_MODE
from pyxis.codec.brics_codec import partial
from .scoring import binding
def library_index(tree_id):
 if type(tree_id)is not int or not 0<=tree_id<2048:raise ValueError('Tree id outside registered cap')
 return None if tree_id%4==0 else ((tree_id//4)*3+(tree_id%4-1))%12
def root_spec(job,tree_id,tokenizer,metadata,rows):
 if len(rows)!=12 or [r['library_index'] for r in rows]!=list(range(12)):raise ValueError('Need twelve ordered own prefixes')
 index=library_index(tree_id);row=copy.deepcopy(rows[index]) if index is not None else None
 ref=job.get('online_archive');dynamic=ref is not None
 if (metadata['target'],metadata['seed'],metadata.get('search_seed'),job['model_source_seed'])!=(job['target'],job['model_source_seed'],job['seed'],job['model_source_seed']):raise ValueError('Fixed model source/search pool crossed')
 if dynamic:
  if metadata.get('online_archive')!=ref or ref['cutoff']>job['dispatch_successes'] or ref['cutoff'] not in job['archive_cutoffs']:raise ValueError('Future/unpinned archive')
 tokens=[tokenizer.bos_token_id] if row is None else row['tokens'];k=0 if row is None else row['cur_step']
 if tokens[0]!=tokenizer.bos_token_id or tokenizer.eos_token_id in tokens or len(tokens)>=1024:raise ValueError('Root EOS/tokencap mismatch')
 if row:
  if not 1<=k<=3 or tokens[-1]!=tokenizer.sep_token_id or tokens.count(tokenizer.sep_token_id)!=k or digest(tokens)!=row['tokens_sha256']:raise ValueError('Root actual boundary/hash')
  if tokenizer.decode(tokens)!=row['sentence'] or partial(row['sentence'])[1]!=row['canonical_prefix']:raise ValueError('Root partial geometry changed')
 return {'schema_version':1,'arm':'O','comparison_arm':job['comparison_arm'],'phase':job['phase'],'target':job['target'],'seed':job['seed'],'model_source_seed':job['model_source_seed'],'tree_id':tree_id,
  'kind':'bos' if row is None else 'prefix','library_index':index,'root_mode':ROOT_MODE,'assets_manifest':job['assets_manifest'],
  'static_prefix':job['asset_entry']['static_prefix'],'bootstrap_actor':job['asset_entry']['actor'],'online_archive':ref,
  'archive_epoch':0 if not dynamic else ref['epoch'],'archive_cutoff':None if not dynamic else ref['cutoff'],
  'archive_library_used':row is not None and dynamic,'online_source_used':row is not None and row.get('source_kind')=='online_current_pool',
  'source_kind':'bos' if row is None else row.get('source_kind','static_training'),'dispatch_successes':job['dispatch_successes'],
  'remaining_success_budget':job['evaluation_success_target']-job['dispatch_successes'],'library_row':row,'library_row_sha256':None if row is None else digest(row),
  'tokens':tokens,'tokens_sha256':digest(tokens),'sentence':tokenizer.decode(tokens),'canonical_prefix':None if row is None else row['canonical_prefix'],
  'mother':None if row is None else row['mother'],'cur_step':k,'max_steps':20,'root_depth':0,'absolute_split_depth':20,
  'effective_max_split_depth':20-k,'remaining_expansion_stages':20-k,'fragment_limit_scope':'expansion stages; complete rollout EOS/1024 cap unchanged'}
def prove_initial_root(tree,spec):
 root=tree.root;state=root.state
 actual={'visits':root.n(),'results':list(root._results),'values':list(root._values),'cached_reward':root._cached_reward,'state_rewards':list(state.rewards),
  'scored_expansion_visits':root._scored_expansion_visits,'scored_expansion_recorded':root._scored_expansion_recorded,'score_widening_events':root._score_widening_events,
  'children':len(root.children),'evaluated_smiles':root._eval_smiles,'evaluated_sentence':root._eval_sentence}
 expected={'visits':0,'results':[],'values':[],'cached_reward':0.,'state_rewards':[],'scored_expansion_visits':0,'scored_expansion_recorded':False,
  'score_widening_events':0,'children':0,'evaluated_smiles':None,'evaluated_sentence':None}
 if actual!=expected:raise ValueError('Root has nonzero prior')
 if root.depth!=0 or root.parent is not None or root.node_id!='root' or state.cur_molecule[0].tolist()!=spec['tokens'] or state.cur_sentence!=spec['sentence'] or state.cur_step!=spec['cur_step'] or state.max_steps!=20 or state.is_terminal() or tree.config.max_split_depth!=20-spec['cur_step']:raise ValueError('Actual root differs')
 return {**copy.deepcopy(spec),'initial_stats':actual}
