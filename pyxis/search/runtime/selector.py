"""O3 registered P/O sibling=.8 with N4 selection; predictions never become true scores."""
import hashlib,json,math,os,random,time
from pathlib import Path
from rdkit import Chem
from .search_chemistry import utility
from .scoring import canonical_identity as stereo_identity
from .search_chemistry import score_decode

UTILITY={'qed_threshold':.5,'sa_threshold':5.,'activity_scale':15.,'infeasible_offset':.05,'violation_weight':.5,'failed_reward':-2.}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def canonical_identity(smiles):
    return stereo_identity(smiles)

def selection_seed(target,seed,tree_id):
    text='R1-selection|'+target+'|'+str(seed)+'|'+str(tree_id)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')

class Ledger:
    def __init__(self,path,identity):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open('x',encoding='utf-8');self.identity=dict(identity)
        self.counts={};self.io_seconds=0.;self.write('identity',**identity)
    def write(self,event,**payload):
        io_start=time.perf_counter()
        row={'schema_version':1,'event':event,'time_unix':time.time(),**payload}
        self.stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        self.stream.flush();os.fsync(self.stream.fileno())
        self.counts[event]=self.counts.get(event,0)+1
        self.io_seconds+=time.perf_counter()-io_start
    def close(self):
        if not self.stream.closed:self.stream.close()
    def metadata(self,evaluation):
        self.close()
        return {'proposal_ledger_file':self.path.relative_to(Path(evaluation)).as_posix(),
                'proposal_ledger_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),
                'proposal_summary':dict(self.counts),'proposal_ledger_io_seconds':self.io_seconds}

PROPOSAL_COUNTS = {'P': 4, 'O': 4}
ROOT_MODE = 'D3_stereo_native_epochal_own_pool_elite_prefix'
_UNSET = object()


def registered_count(arm, proposal_count=_UNSET):
    if arm not in PROPOSAL_COUNTS:
        raise ValueError('O3 comparison arm must be P or O')
    expected = PROPOSAL_COUNTS[arm]
    if proposal_count is not _UNSET and (type(proposal_count) is not int or proposal_count != expected):
        raise ValueError('Proposal count differs from the registered comparison arm')
    return expected


class RolloutSelector:
    def __init__(self,arm,target,seed,tree_id,ledger,predictor=None,proposal_count=_UNSET):
        self.proposal_count=registered_count(arm,proposal_count)
        if predictor is None:raise ValueError('Both O3 arms require the matching frozen predictor')
        self.arm=arm;self.search_mode='R';self.root_mode=ROOT_MODE
        self.ledger=ledger;self.predictor=predictor
        self.seed=selection_seed(target,seed,tree_id);self.rng=random.Random(self.seed)
        self.batch_count=0;self.generation_count=0;self.current=None
        self.target=target;self.source_seed=seed;self.tree_id=tree_id
        self.action_ledger=None;self.action_context=None;self.action_count=0
    def _start(self,node,kind):
        if self.current is not None:raise RuntimeError('Nested rollout batch')
        prefix=node.state.cur_molecule[0].tolist()
        b={'batch_id':self.batch_count,'node_id':node.node_id,'kind':kind,
           'prefix_tokens':prefix,'prefix_sha256':digest(prefix),'prefix_sentence':node.state.cur_sentence}
        self.batch_count+=1;self.current=b
        self.ledger.write('batch_start',**b,arm=self.arm,search_mode=self.search_mode,
            root_mode=self.root_mode,proposal_count=self.proposal_count,
            effective_proposal_count=0 if kind=='terminal' else self.proposal_count)
        return b
    def generation(self,state,original,parameters):
        generation_id=self.generation_count;self.generation_count+=1
        prefix=state.cur_molecule[0].tolist()
        context=self.current or {}
        fields={'generation_id':generation_id,'phase':'rollout' if self.current else 'tree_action',
            'batch_id':context.get('batch_id'),'node_id':context.get('node_id'),
            'input_tokens':prefix,'parameters':parameters}
        if self.current is None and self.action_context is not None:
            fields.update({k:self.action_context[k] for k in ('action_group_id','outer_attempt','conditional_attempt')})
        self.ledger.write('generation_start',**fields)
        started=time.perf_counter()
        try:
            result=original();tokens,sentence,eos=result
            self.ledger.write('generation_return',**fields,output_tokens=list(tokens),sentence=sentence,
                has_eos=bool(eos),generated_tokens=len(tokens)-len(prefix),generation_seconds=time.perf_counter()-started)
            return result
        except BaseException as error:
            self.ledger.write('generation_error',**fields,error_type=type(error).__name__,error=repr(error),
                generation_seconds=time.perf_counter()-started)
            raise
    def action_event(self,event,**payload):
        if self.action_ledger is None:raise RuntimeError('O3 action ledger is required')
        if event=='action_start':
            if self.action_context is not None:raise RuntimeError('Nested action group')
            self.action_context={'action_group_id':self.action_count,'outer_attempt':None,'conditional_attempt':None}
            self.action_count+=1
        if self.action_context is None:raise RuntimeError('Missing action context')
        if event=='conditional_attempt':
            self.action_context.update(outer_attempt=payload['outer_attempt'],conditional_attempt=payload['conditional_attempt'])
        fields={'action_group_id':self.action_context['action_group_id'],**payload}
        self.action_ledger.write(event,**fields)
        if event in ('action_installed','action_error'):self.action_context=None

    def choose(self,predictions):
        if len(predictions)!=self.proposal_count:raise ValueError('Prediction count differs from registered N')
        scores=[]
        for p in predictions:
            if p['status']=='invalid':scores.append(UTILITY['failed_reward']);continue
            if p['status']!='ok':raise ValueError('Unexpected prediction status')
            ds=float(p['predicted_docking_affinity'])
            if not all(math.isfinite(float(v)) for v in (ds,p['qed'],p['sa_raw'])):raise ValueError('Nonfinite prediction/property')
            scores.append(utility({'status':'ok','activity':-ds,'qed':p['qed'],'sa_raw':p['sa_raw']},UTILITY))
        draw=self.rng.random()
        if all(p['status']=='invalid' for p in predictions):index=0;branch='all_invalid'
        elif draw<.25:index=self.rng.randrange(self.proposal_count);branch='exploration'
        else:index=max(range(self.proposal_count),key=lambda i:scores[i]);branch='exploitation'
        return index,branch,draw,scores
    def rollout(self,node,decode):
        b=self._start(node,'rollout');started=time.perf_counter()
        proposals=[]
        try:
            for index in range(self.proposal_count):
                t=time.perf_counter()
                tokens,sentence,eos=node.state.generate_fragment(cur_molecule=node.state.cur_molecule,
                    max_seq_len=1024,temperature=1.0,top_k=None,stream=False,rp=1.0,kv_cache=True,is_simulation=True)
                generated=time.perf_counter()-t
                tokens=list(tokens)
                if tokens[:len(b['prefix_tokens'])]!=b['prefix_tokens']:raise ValueError('Rollout prefix identity mismatch')
                t=time.perf_counter();_,smiles=score_decode(sentence,True);identity=canonical_identity(smiles)
                p={'index':index,'tokens':tokens,'sentence':sentence,'smiles':smiles,**identity,
                   'has_eos':bool(eos),'at_length_cap':not bool(eos) and len(tokens)>=1024,
                   'length_limit_reached':len(tokens)>=1024,
                   'generated_tokens':len(tokens)-len(b['prefix_tokens']),
                   'generation_seconds':generated,'conversion_seconds':time.perf_counter()-t}
                proposals.append(p);self.ledger.write('proposal',batch_id=b['batch_id'],node_id=node.node_id,**p)
            predictions=self.predictor.predict_candidates([p['smiles'] for p in proposals])
            if len(predictions)!=self.proposal_count:raise ValueError('Predictor changed proposal count')
            for p,q in zip(proposals,predictions):
                if (q['status']=='ok')!=p['valid'] or q.get('canonical')!=p['canonical']:
                    raise ValueError('Predictor canonical identity/validity mismatch')
            index,branch,draw,utilities=self.choose(predictions)
            stats=dict(self.predictor.last_batch_stats)
            chosen=proposals[index]
            self.ledger.write('selection',batch_id=b['batch_id'],node_id=node.node_id,
                selected_index=index,branch=branch,selection_seed=self.seed,
                draw=draw,predictions=predictions,utilities=utilities,predictor_stats=stats,
                proposal_count=self.proposal_count,effective_proposal_count=len(proposals),
                arm=self.arm,search_mode=self.search_mode,root_mode=self.root_mode,unique_valid=len({p['canonical'] for p in proposals if p['valid']}),
                invalid_count=sum(not p['valid'] for p in proposals),selection_elapsed_seconds=time.perf_counter()-started)
            # Transactional trace only; these are the already-selected authentic complete tokens.
            # No extra generation, selection, prediction or random draw.
            actual_tokens=list(chosen['tokens'])
            actual_eos=node.state.tokenizer.eos_token_id in actual_tokens
            self.current.update(selected_index=index,raw_smiles=chosen['smiles'],sentence=chosen['sentence'],
                tokens=actual_tokens,has_eos=actual_eos,
                at_length_cap=not actual_eos and len(actual_tokens)>=1024)
            (rv,rq,rs),value=node.state.get_reward(chosen['smiles'])
            result=((rv,rq,rs),value,chosen['smiles'],chosen['sentence'])
            self.ledger.write('evaluation_return',batch_id=b['batch_id'],node_id=node.node_id,
                result=list(result),selected_index=index)
            return result
        except BaseException as e:
            self.ledger.write('batch_error',batch_id=b['batch_id'],node_id=node.node_id,
                error_type=type(e).__name__,error=repr(e),generated_count=len(proposals))
            raise
        finally:self.current=None
    def terminal(self,node,original):
        b=self._start(node,'terminal')
        actual_tokens=list(b['prefix_tokens'])
        actual_eos=node.state.tokenizer.eos_token_id in actual_tokens
        self.current.update(tokens=actual_tokens,sentence=node.state.cur_sentence,
            has_eos=actual_eos,at_length_cap=not actual_eos and len(actual_tokens)>=1024,
            selected_index=None)
        try:
            result=original()
            self.ledger.write('evaluation_return',batch_id=b['batch_id'],node_id=node.node_id,result=list(result),selected_index=None)
            return result
        except BaseException as e:
            self.ledger.write('batch_error',batch_id=b['batch_id'],node_id=node.node_id,
                error_type=type(e).__name__,error=repr(e),generated_count=0)
            raise
        finally:self.current=None

class ActionLedger(Ledger):
    def metadata(self,evaluation):
        self.close()
        return {'action_ledger_file':self.path.relative_to(Path(evaluation)).as_posix(),
                'action_ledger_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),
                'action_summary':dict(self.counts),'action_ledger_io_seconds':self.io_seconds}
