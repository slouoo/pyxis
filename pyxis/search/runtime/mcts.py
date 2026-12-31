import re
import math
from numbers import Real
from pyxis.docking.chem_utils import get_sa, get_qed
from .search_chemistry import decode_state as sentence2mol, score_decode
from .search_chemistry import get_morgan_fingerprint, is_too_similar_to_children
import time
import numpy as np
from collections import deque
from rdkit import Chem, DataStructs
import torch
from tqdm import tqdm
import pickle

class MCTSConfig:
    value_weight = 0
    search_time = 500
    min_terminals = -1
    max_split_depth = 10
    init_children = 20
    n_total_children = 8
    c_param = 5
    mean_max_alpha = 0.5
    widening_mode = 'legacy_reward'
    width_increase_factor = 2
    add_value_weight = 0.0
    n_simulations = 1
    fastrollout_weight = 1.0
    greedy_path = False
    max_n_repeat = 5
    sibling_similarity_threshold = 0.8

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        threshold=self.sibling_similarity_threshold
        if isinstance(threshold,bool) or not isinstance(threshold,Real) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('sibling_similarity_threshold must be finite in [0,1]')
        self.mean_max_alpha = self.validate_mean_max_alpha(self.mean_max_alpha)
        if self.widening_mode not in ('legacy_reward', 'score_visits'):
            raise ValueError('widening_mode must be legacy_reward or score_visits')
        if self.widening_mode == 'score_visits' and (self.init_children != 4 or self.n_total_children != 4):
            raise ValueError('score_visits requires init_children=4 and n_total_children=4')

    @staticmethod
    def validate_mean_max_alpha(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('mean_max_alpha must be a finite real number in [0, 1]')
        return float(value)

class MolecularProblemState:

    def __init__(self, model, tokenizer, predictor, cur_molecule=None, cur_step=0, max_steps=10, is_terminate=False, rewards=None, has_optimized=False):
        self.predictor = predictor
        self.cur_molecule = cur_molecule
        self.model = model
        self.tokenizer = tokenizer
        sentence = self.tokenizer.decode(self.cur_molecule[0])
        self.cur_sentence = sentence
        self.cur_step = cur_step
        self.max_steps = max_steps
        self.is_terminate = is_terminate
        self.rewards = rewards if rewards is not None else []
        self.has_optimized = has_optimized

    def get_cur_molecule(self):
        return self.cur_molecule

    def get_cur_step(self):
        return self.cur_step

    def is_terminal(self):
        has_eos = self.check_eos_exist()
        max_lines_reached = self.cur_step >= self.max_steps
        return has_eos or max_lines_reached or self.is_terminate

    def check_eos_exist(self):
        if '[EOS]' in self.cur_sentence:
            return True
        else:
            return False

    @staticmethod
    def extract_smiles(completion):
        SMILES_RE = re.compile('(?:SMILES:\\s*)([A-Za-z0-9@+\\-\\[\\]\\(\\)=#$%]+)')
        match = SMILES_RE.search(completion)
        if match:
            return match.group(1).strip()
        else:
            return '<INVALID_SMILES>'

    def is_correct(self):
        predicted_smiles = self.extract_smiles(self.cur_molecule)
        if predicted_smiles == '<INVALID_SMILES>':
            return False
        return predicted_smiles

    def get_value(self):
        _, smiles = sentence2mol(self.cur_sentence, True) if self.check_eos_exist() else (None, None)
        (rv, rq, rs), value = self.get_reward(smiles)
        return ((rv, rq, rs), value)

    def get_reward(self, smiles):
        record = self.predictor.score(smiles)
        if record['status'] != 'ok':
            return ((-1.0, record.get('qed') or 0.0, record.get('sa_desirability') or 0.0), record['search_reward'])
        return ((record['activity'], record['qed'], record['sa_desirability']), record['search_reward'])

    def cond_actions(self, to_end=False, is_greedy=False):
        n_attempts = 5
        engine=getattr(self.predictor,'engine',None)
        observed=engine is not None and getattr(engine,'action_context',None) is not None
        for attempt in range(n_attempts):
            try:
                outer=getattr(self,'_action_outer_attempt',None)
                if observed:
                    engine.action_event('conditional_attempt',outer_attempt=outer,conditional_attempt=attempt+1,to_end=bool(to_end))
                    first_generation=engine.generation_count
                if to_end:
                    action, smiles_answer, has_end_token = self.action2end(is_greedy=is_greedy)
                else:
                    action, smiles_answer, has_end_token = self.actions(is_greedy=is_greedy)
                empty=len(action)==0
                if observed:
                    engine.action_event('conditional_return',outer_attempt=outer,conditional_attempt=attempt+1,
                        generation_ids=list(range(first_generation,engine.generation_count)),output_tokens=list(action),
                        sentence=smiles_answer,has_end_token=bool(has_end_token),empty_action=empty,retry_empty=bool(empty and not to_end))
                if not to_end and empty:
                    continue
                return (action, smiles_answer, has_end_token)
            except Exception:
                # O3 records at outer action boundary; exceptions propagate unchanged.
                raise

    def actions(self, is_greedy=False):
        temperature = 0.0 if is_greedy else 1.0
        action, smiles_answer, has_end_token = self.generate_fragment(cur_molecule=self.cur_molecule, max_seq_len=1024, temperature=temperature, top_k=None, stream=False, rp=1.0, kv_cache=True, is_simulation=False)
        return (action, smiles_answer, has_end_token)

    def take_action(self, action):
        new_answer = torch.as_tensor(action, dtype=self.cur_molecule.dtype, device=self.cur_molecule.device).unsqueeze(0)
        next_state = MolecularProblemState(model=self.model, tokenizer=self.tokenizer, predictor=self.predictor, cur_molecule=new_answer, cur_step=self.cur_step + 1, max_steps=self.max_steps, is_terminate=False)
        return next_state

    def action2end(self, is_greedy):
        temperature = 0.0 if is_greedy else 1.0
        action, smiles_answer, has_end_token = self.generate_fragment(cur_molecule=self.cur_molecule, max_seq_len=1024, temperature=temperature, top_k=None, stream=False, rp=1.0, kv_cache=True, is_simulation=True)
        return (action, smiles_answer, has_end_token)

    def take_action_end(self, is_greedy=False):
        assert is_greedy == False
        if self.is_terminal():
            return self
        n_attempts = 20
        final_action = ''
        for attempt in range(n_attempts):
            try:
                final_action, smiles_answer, has_end_token = self.action2end(is_greedy=is_greedy)
                break
            except Exception:
                # No recovery by extra generation after a system exception.
                raise
        n_steps = smiles_answer.count('[SEP]')
        answer_updated = torch.as_tensor(final_action, dtype=self.cur_molecule.dtype, device=self.cur_molecule.device).unsqueeze(0)
        end_state = MolecularProblemState(model=self.model, tokenizer=self.tokenizer, predictor=self.predictor, cur_molecule=answer_updated, cur_step=self.cur_step + n_steps, max_steps=1000, is_terminate=True)
        return end_state

    def generate_fragment(self, cur_molecule, max_seq_len, temperature, top_k, stream, rp, kv_cache, is_simulation):
        engine = getattr(self.predictor, 'engine', None)
        def original():
            return self._original_generate_fragment(cur_molecule, max_seq_len, temperature, top_k, stream, rp, kv_cache, is_simulation)
        if engine is not None:
            return engine.generation(self, original, dict(max_seq_len=max_seq_len, temperature=temperature,
                top_k=top_k, stream=stream, rp=rp, kv_cache=kv_cache, is_simulation=is_simulation))
        return original()

    def _original_generate_fragment(self, cur_molecule, max_seq_len, temperature, top_k, stream, rp, kv_cache, is_simulation):
        with torch.no_grad():
            res_y = self.model.generate(cur_molecule, self.tokenizer, max_new_tokens=max_seq_len, temperature=temperature, top_k=top_k, stream=stream, rp=rp, kv_cache=kv_cache, is_simulation=is_simulation)
            try:
                y = next(res_y)
            except StopIteration as error:
                raise RuntimeError('Generator returned no rollout output') from error
            history_idx = 0
            complete_answer = cur_molecule[0].tolist()
            while y != None:
                answer = y[0].tolist()
                complete_answer += answer[history_idx:]
                try:
                    y = next(res_y)
                except StopIteration:
                    break
                history_idx = len(answer)
                if not stream:
                    break
        smiles_answer = self.tokenizer.decode(complete_answer)
        has_end_token = False
        if '[EOS]' in smiles_answer:
            has_end_token = True
        return (complete_answer, smiles_answer, has_end_token)

class MonteCarloTreeSearchNode:

    def __init__(self, state, config, parent=None, parent_action=None, depth=0, node_id=None, n_repeat_by_parent=1):
        self.config = config
        self.state = state
        self.parent = parent
        self.parent_action = parent_action
        self.children = []
        self._number_of_visits = 0
        self._results = []
        self._values = []
        self._cached_reward = 0.0
        self._eval_smiles = None
        self._eval_sentence = None
        self.depth = depth
        self.node_id = node_id
        self.n_repeat_by_parent = n_repeat_by_parent
        self.n_repeat = 0
        if self.config.max_split_depth < 0:
            self.config.max_split_depth = self.depth
        if self.depth == 0:
            self.n_total_children_adaptive = self.config.init_children if self.config.init_children > -1 else self.config.init_children
        elif self.depth > self.config.max_split_depth:
            self.n_total_children_adaptive = 1
        else:
            self.n_total_children_adaptive = self.config.n_total_children
        self.max_q_diff = 0
        self.expandable = True
        # Diagnostic accounting only; the legacy UCT visits and rewards are untouched.
        self._scored_expansion_visits = 0
        self._scored_expansion_recorded = False
        self._score_widening_events = 0

    def n(self):
        return self._number_of_visits

    def q(self):
        return np.sum(self._results)

    def result(self):
        return self._results

    def is_terminal_node(self):
        return self.state.is_terminal()

    def is_fully_expanded(self):
        if self.config.widening_mode == 'score_visits':
            self._refresh_score_visit_width()
        return len(self.children) >= self.n_total_children_adaptive

    def n_children(self):
        return len(self.children)

    def total_number_nodes(self):
        tot_node = 1
        for child in self.children:
            tot_node += child.total_number_nodes()
        return tot_node

    def get_ancestor_child_indices(self):
        indices = []
        current_node = self
        while current_node.parent is not None:
            index = current_node.parent.children.index(current_node)
            indices.append(index)
            current_node = current_node.parent
        return indices[::-1]

    def retrieve_origin_value(self):
        return self._values[0] if len(self._values) > 0 else None

    def set_cached_reward(self, rv, rq, rs, raw_value, eval_smiles=None, eval_sentence=None):
        self._values = (rv, rq, rs)
        self._cached_reward = raw_value
        self._eval_smiles = eval_smiles
        self._eval_sentence = eval_sentence

    def get_cached_reward(self):
        return self._cached_reward

    def get_evaluated_smiles(self):
        if self._eval_smiles is not None:
            return self._eval_smiles
        _, smi = score_decode(self.state.cur_sentence, True)
        return smi

    def get_evaluated_sentence(self):
        return self._eval_sentence if self._eval_sentence is not None else self.state.cur_sentence

    def expand(self):
        action, has_end_token, n_repeat = self.get_acceptable_action()
        self.n_repeat = n_repeat
        next_state = self.state.take_action(action)
        cur_n_children = len(self.children)
        cur_node_id = self.node_id
        child_node = MonteCarloTreeSearchNode(state=next_state, config=self.config, parent=self, parent_action=action, depth=self.depth + 1, node_id=f'{cur_node_id}-{cur_n_children}' if cur_node_id else None, n_repeat_by_parent=n_repeat)
        self.children.append(child_node)
        engine=getattr(self.state.predictor,'engine',None)
        if engine is not None:
            engine.action_event('action_installed',parent_node_id=self.node_id,child_node_id=child_node.node_id,
                tokens=child_node.state.cur_molecule[0].tolist(),sentence=child_node.state.cur_sentence,
                depth=child_node.depth,cur_step=child_node.state.cur_step,n_repeat_by_parent=n_repeat)
        return child_node

    def get_acceptable_action(self):
        children_fps = []
        sibling_fps = []
        siblings = []
        for child in self.children:
            child_mol, child_smiles = sentence2mol(child.state.cur_sentence, True)
            fp = get_morgan_fingerprint(child_mol)
            sibling_fps.append(fp)
            siblings.append({'node_id':child.node_id,'tokens':child.state.cur_molecule[0].tolist(),
                'sentence':child.state.cur_sentence,'smiles':child_smiles,'fp_valid':fp is not None})
            if fp is not None:
                children_fps.append(fp)
        n_repeat = 0
        to_end = self.config.max_split_depth <= self.depth + 1
        is_greedy = self.config.greedy_path and len(self.children) == 0
        threshold=self.config.sibling_similarity_threshold
        engine=getattr(self.state.predictor,'engine',None)
        observe=engine.action_event if engine is not None else lambda *args,**kwargs:None
        observe('action_start',parent_node_id=self.node_id,child_node_id=f'{self.node_id}-{len(self.children)}' if self.node_id else None,
            parent_tokens=self.state.cur_molecule[0].tolist(),parent_sentence=self.state.cur_sentence,
            parent_depth=self.depth,parent_cur_step=self.state.cur_step,siblings=siblings,
            to_end=bool(to_end),is_greedy=bool(is_greedy),threshold=threshold,max_n_repeat=self.config.max_n_repeat)
        try:
            while True:
                outer=n_repeat+1
                self.state._action_outer_attempt=outer
                action, smiles_answer, has_end_token = self.state.cond_actions(to_end=to_end, is_greedy=is_greedy)
                started=time.perf_counter()
                new_mol, new_smiles = sentence2mol(smiles_answer, True)
                new_fp = get_morgan_fingerprint(new_mol)
                similarities=[None if new_fp is None or fp is None else float(DataStructs.TanimotoSimilarity(new_fp,fp)) for fp in sibling_fps]
                too_similar=False if new_fp is None else is_too_similar_to_children(new_fp,children_fps,threshold=threshold)
                rejected=new_fp is None or too_similar
                if rejected:n_repeat+=1
                forced=rejected and n_repeat>=self.config.max_n_repeat
                reason='invalid_fingerprint' if new_fp is None else 'similar_to_sibling' if too_similar else 'acceptable'
                observe('action_attempt',outer_attempt=outer,output_tokens=list(action),sentence=smiles_answer,
                    smiles=new_smiles,has_end_token=bool(has_end_token),fp_valid=new_fp is not None,
                    sibling_similarities=similarities,too_similar=bool(too_similar),threshold=threshold,
                    n_repeat=n_repeat,decision='forced' if forced else 'rejected' if rejected else 'accepted',
                    reason=reason,similarity_seconds=time.perf_counter()-started)
                if not rejected or forced:break
            observe('action_end',parent_node_id=self.node_id,selected_tokens=list(action),selected_sentence=smiles_answer,
                has_end_token=bool(has_end_token),n_repeat=n_repeat,outer_attempts=outer,forced=bool(forced))
            return (action, has_end_token, n_repeat)
        except BaseException as error:
            observe('action_error',parent_node_id=self.node_id,error_type=type(error).__name__,error=repr(error),n_repeat=n_repeat)
            raise

    def can_expand(self):
        return not self.is_terminal_node() and (not self.is_fully_expanded())

    def has_expandable_descendant(self):
        if self.config.widening_mode == 'score_visits':
            self._refresh_score_visit_width()
        if not self.expandable:
            return False
        if self.can_expand():
            return True
        for child in self.children:
            if child.has_expandable_descendant():
                return True
        self.expandable = False
        return False

    def best_child(self, alpha=None):
        alpha = self.config.mean_max_alpha if alpha is None else MCTSConfig.validate_mean_max_alpha(alpha)
        valid_children = []
        for child in self.children:
            if child.has_expandable_descendant():
                valid_children.append(child)
        if not valid_children:
            return None
        choices_weights = []
        for c in valid_children:
            exploit = alpha * c.q() / c.n() + (1 - alpha) * max(c.result())
            explore = np.sqrt(np.log(self.n()) / c.n())
            uct_value = exploit + self.config.c_param * explore
            choices_weights.append(uct_value)
        idx = np.argmax(choices_weights)
        return valid_children[idx]

    def backpropagate(self, value):
        self._number_of_visits += 1
        self._results.append(value)
        if self.parent:
            self.parent.backpropagate(value)

    def _tree_policy(self):
        current_node = self
        while not current_node.is_terminal_node():
            current_node.update_n_total_children(self.config.width_increase_factor)
            if not current_node.is_fully_expanded():
                return (current_node.expand(), True)
            else:
                current_node = current_node.best_child()
                if current_node is None:
                    return (self, False)
        return (current_node, False)

    def add_value(self, is_additional=False):
        engine = getattr(self.config, 'rollout_engine', None)
        if engine is not None:
            return engine.terminal(self, lambda: self._original_add_value(is_additional))
        return self._original_add_value(is_additional)

    def _original_add_value(self, is_additional=False):
        (rv, rq, rs), raw_value = self.state.get_value()
        _, smiles = score_decode(self.state.cur_sentence, True)
        return ((rv, rq, rs), raw_value, smiles, self.state.cur_sentence)

    def add_simulate(self):
        (rv, rq, rs), value, smiles, sentence = self.fast_rollout_evaluation()
        return ((rv, rq, rs), value, smiles, sentence)

    def fast_rollout_evaluation(self):
        engine = getattr(self.config, 'rollout_engine', None)
        if engine is not None:
            return engine.rollout(self, score_decode)
        action, smiles_answer, has_end_token = self.state.generate_fragment(cur_molecule=self.state.cur_molecule, max_seq_len=1024, temperature=1.0, top_k=None, stream=False, rp=1.0, kv_cache=True, is_simulation=True)
        _, smiles = score_decode(smiles_answer, True)
        (rv, rq, rs), value = self.state.get_reward(smiles)
        return ((rv, rq, rs), value, smiles, smiles_answer)

    def update_n_total_children(self, increase_factor):
        if self.config.widening_mode == 'score_visits':
            self._refresh_score_visit_width()
            return
        if not self.children:
            return
        values = [np.sum(child.q()) / child.n() for child in self.children]
        values = np.array(values)
        mean_value = np.mean(values)
        diff_values = np.abs(values - mean_value)
        value_diff = np.max(diff_values)
        if value_diff > self.max_q_diff:
            self.max_q_diff = value_diff
        new_n_total_children = min(int(increase_factor * value_diff), 10)
        if new_n_total_children > self.n_total_children_adaptive:
            self.n_total_children_adaptive = new_n_total_children

    def _refresh_score_visit_width(self):
        # Preserve terminal eligibility and the original depth>max_split_depth width1.
        if self.is_terminal_node() or self.depth > self.config.max_split_depth:
            return
        width = min(8, max(4, math.isqrt(self._scored_expansion_visits)))
        if width > self.n_total_children_adaptive:
            self.n_total_children_adaptive = width
            self._score_widening_events += 1
            self.expandable = True

    def record_scored_expansion(self):
        """Record one returned score on this new node; never alter legacy backprop."""
        if self._scored_expansion_recorded:
            raise RuntimeError('A newly expanded node may be recorded only once')
        self._scored_expansion_recorded = True
        node = self
        while node is not None:
            node._scored_expansion_visits += 1
            if node.config.widening_mode == 'score_visits':
                # A descendant may have gained a width slot even when this node did not.
                node.expandable = True
            node = node.parent

    def widening_metadata(self):
        """Read-only counters, not successful unique oracle calls or a score summary."""
        return {
            'widening_mode': self.config.widening_mode,
            'scored_expansion_visits': self._scored_expansion_visits,
            'scored_expansion_recorded': self._scored_expansion_recorded,
            'allowed_children': self.n_total_children_adaptive,
            'actual_children': len(self.children),
            'score_widening_events': self._score_widening_events,
            'depth': self.depth,
            'terminal': self.is_terminal_node(),
            'n_repeat_by_parent':self.n_repeat_by_parent,'n_repeat':self.n_repeat,
            'sibling_similarity_threshold':self.config.sibling_similarity_threshold,
        }

    def best_action_global_leaf(self):
        if self.is_terminal_node():
            return self
        best_leaf = None
        highest_reward = float('-inf')
        for child in self.children:
            leaf = child.best_action_global_leaf()
            if leaf is None:
                continue
            current_reward = max(leaf.result()) if leaf.result() else 0
            if current_reward > highest_reward:
                highest_reward = current_reward
                best_leaf = leaf
        return best_leaf

    def best_scored_node(self):
        best_node = self if len(self._values) > 0 else None
        best_reward = self.get_cached_reward() if best_node is not None else float('-inf')
        for child in self.children:
            child_best = child.best_scored_node()
            if child_best is None:
                continue
            child_reward = child_best.get_cached_reward()
            if child_reward > best_reward:
                best_node = child_best
                best_reward = child_reward
        return best_node

    def top_scored_nodes(self, limit=1):
        scored_nodes = []
        queue = deque([self])
        while queue:
            node = queue.popleft()
            if len(node._values) > 0:
                scored_nodes.append(node)
            queue.extend(node.children)
        scored_nodes.sort(key=lambda n: n.get_cached_reward(), reverse=True)
        unique_nodes = []
        seen_smiles = set()
        for node in scored_nodes:
            smi = node.get_evaluated_smiles()
            if smi is None or smi in seen_smiles:
                continue
            unique_nodes.append(node)
            seen_smiles.add(smi)
            if len(unique_nodes) >= limit:
                break
        return unique_nodes

    def best_child_greedy(self):
        if not self.children:
            return None
        choices = [c.q() / c.n() if c.n() > 0 else 0 for c in self.children]
        idx = np.argmax(choices)
        return self.children[idx]

    def best_action_greedy(self):
        leaf = self.best_action_greedy_leaf()
        rv, rq, rs = leaf._values
        _, smi = sentence2mol(leaf.state.cur_sentence, True)
        return (rv, rq, rs, smi, leaf.state.cur_sentence)

    def best_action_greedy_leaf(self):
        current_node = self
        while not current_node.is_terminal_node():
            next_node = current_node.best_child_greedy()
            if next_node is None:
                break
            current_node = next_node
        return current_node

    def get_end_state(self):
        end_state = self.state.take_action_end(is_greedy=False)
        return end_state

    def generate_all_paths(self):
        all_paths = []
        all_path_set = set()
        queue = deque(self.children)
        while queue:
            cur = queue.popleft()
            cur_path = cur.state.cur_molecule
            if cur_path in all_path_set:
                continue
            all_paths.append({'path': cur_path, 'depth': cur.depth, 'score': cur.get_cached_reward(), 'is_terminal': cur.is_terminal_node()})
            all_path_set.add(cur_path)
            queue.extend(cur.children)
        return all_paths

class MCTS:

    def __init__(self, initial_state, config, args=None):
        self.initial_state = initial_state
        self.config = config
        self.args = args
        self.root = None
        self.max_search_depth = 0
        self.unique_nodes = set()
        self.time_taken = 0

    def run_mcts(self):
        if self.root is None:
            self.root = MonteCarloTreeSearchNode(state=self.initial_state, config=self.config, depth=0, node_id='root')
        search_iter = 0
        n_terminals = 0
        n_steps, n_rollouts, n_requests = (0, 0, 0)
        pbar = tqdm(range(self.config.search_time), desc='MCTS simulations', leave=True)
        while search_iter < self.config.search_time or n_terminals < self.config.min_terminals:
            search_iter += 1
            pbar.update(1)
            v, is_expand = self.root._tree_policy()
            if is_expand:
                reward = 0.0
                rv, rq, rs = (-1.0, -1.0, -1.0)
                eval_smiles, eval_sentence = (None, None)
                has_returned_score = False
                if self.config.value_weight > 0:
                    (rv, rq, rs), raw_value, eval_smiles, eval_sentence = v.add_value(is_additional=False)
                    reward += self.config.value_weight * raw_value
                    has_returned_score = True
                if self.config.n_simulations > 0 and self.config.fastrollout_weight > 0:
                    if v.is_terminal_node():
                        (rv, rq, rs), raw_value, eval_smiles, eval_sentence = v.add_value(is_additional=False)
                        reward += self.config.fastrollout_weight * raw_value
                        has_returned_score = True
                    else:
                        (rv, rq, rs), raw_value, eval_smiles, eval_sentence = v.add_simulate()
                        reward += self.config.fastrollout_weight * raw_value
                        has_returned_score = True
                v.set_cached_reward(rv, rq, rs, reward, eval_smiles=eval_smiles, eval_sentence=eval_sentence)
                v.backpropagate(reward)
                if has_returned_score:
                    v.record_scored_expansion()
                parent_action = v.parent_action if v.parent_action else ''
                n_action_steps = parent_action.count(13) - 1
                n_steps += n_action_steps
                n_rollouts += 1
                n_requests += v.n_repeat_by_parent * n_action_steps
                if v.is_terminal_node():
                    n_terminals += 1
            else:
                reward = v.get_cached_reward()
                v.backpropagate(reward)
            if v.depth > self.max_search_depth:
                self.max_search_depth = v.depth
        best_leaf = self.root.best_action_global_leaf()
        if best_leaf is None or len(best_leaf._values) == 0:
            best_leaf = self.root.best_scored_node()
        if best_leaf is None:
            pbar.close()
            raise RuntimeError('MCTS finished without any evaluated node. Increase --search_time or check generation failures.')
        rv, rq, rs = best_leaf._values
        smi = best_leaf.get_evaluated_smiles()
        cur_sentence = best_leaf.get_evaluated_sentence()
        pbar.close()
        self.total_rollouts = n_rollouts
        self.total_steps = n_steps
        self.total_requests = n_requests
        return (rv, rq, rs, smi, cur_sentence)

    def top_results(self, limit=1):
        if not self.root:
            return []
        results = []
        for node in self.root.top_scored_nodes(limit=limit):
            rv, rq, rs = node._values
            results.append((rv, rq, rs, node.get_evaluated_smiles(), node.get_evaluated_sentence(), node.get_cached_reward()))
        return results

    def run(self):
        start_time = time.time()
        rv, rq, rs, smi, cur_sentence = self.run_mcts()
        end_time = time.time()
        self.time_taken = end_time - start_time
        print(f'run_time:{self.time_taken / 60:.2f}min')
        return (rv, rq, rs, smi, cur_sentence)

    def get_time(self):
        return self.time_taken

    def get_max_search_depth(self):
        return self.max_search_depth

    def get_all_paths(self):
        return self.root.generate_all_paths() if self.root else []

    def get_final_state_greedy(self):
        if not self.root:
            return None
        greedy_leaf = self.root.best_action_greedy()
        return greedy_leaf.get_end_state()

    def get_final_state_global(self):
        if not self.root:
            return None
        best_leaf = self.root.best_action_global_leaf()
        return best_leaf.get_end_state()

    def save_tree(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.root, f)

    @classmethod
    def load_tree(cls, filename, config):
        with open(filename, 'rb') as f:
            root = pickle.load(f)
        mcts_recover = cls(initial_state=None, config=config)
        mcts_recover.root = root
        return mcts_recover
