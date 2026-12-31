"""Pure-Python lexical checks for frozen StereoLinkGPT-v1 tokens.

No RDKit and no chemical-validity claim. Graph, valence and stereo reconstruction
are independent audited checks on the authoritative host.
"""
import re
from collections import Counter

TOKEN_RE = re.compile(r'(\[[^\]]+\]|Br?|Cl?|Si|Se|Na|Li|Mg|Ca|Al|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|\*|\$|%[0-9]{2}|[0-9])')
PORT_RE = re.compile(r'\[PORT_([0-9]+)\]')
CONTROLS = {'[PAD]','[ANS]','[RB]','[HD]','[HA]','[AR]','[logp]',
            '[tpsa]','[NUM]','[UNK]','[CLS]','[MASK]'}
BOUNDARIES = {'[BOS]','[SEP]','[EOS]'}
BOND_TYPES = {'-':'SINGLE','/':'SINGLE','\\':'SINGLE',
              '=':'DOUBLE','#':'TRIPLE',':':'AROMATIC','~':'UNSPECIFIED'}

def render_tokens(tokens):
    """Exact codec_v2 untokenize semantics; tokens is a list of strings."""
    out,chunk=[],[]
    for token in tokens:
        if not isinstance(token,str):
            raise TypeError("render_tokens requires string tokens")
        if token in BOUNDARIES:
            if chunk:
                out.append(''.join(chunk));chunk=[]
            out.append(token)
        else:
            chunk.append(token)
    if chunk:
        out.append(''.join(chunk))
    return ' '.join(out)

def tokenize_sequence(sequence,vocab):
    """Frozen lexicalization and literal-bracket fallback, no truncation/UNK."""
    vocabulary=vocab['tokens'] if isinstance(vocab,dict) else list(vocab)
    fixed=set(vocabulary); result=[]
    for part in sequence.split(' '):
        if part in BOUNDARIES:
            if part not in fixed:
                raise ValueError("Missing boundary vocabulary token")
            result.append(part);continue
        lexical=TOKEN_RE.findall(part)
        if ''.join(lexical)!=part:
            raise ValueError("token_coverage")
        for atom in lexical:
            if atom in fixed:
                result.append(atom)
            elif atom.startswith('[') and atom.endswith(']'):
                if any(character not in fixed for character in atom):
                    raise ValueError("unencodable_atom_literal")
                result.extend(list(atom))
            else:
                raise ValueError("unencodable_token")
    return result

def _fragment_checks(fragment,index,failures):
    """Finite lexical scope: balanced syntax and explicit port-neighbor bonds."""
    lexical=TOKEN_RE.findall(fragment)
    if ''.join(lexical)!=fragment:
        failures.append('fragment_token_coverage')
        return []
    depth=0;rings=Counter();ports=[]
    for pos,token in enumerate(lexical):
        if token=='(':
            depth+=1
        elif token==')':
            depth-=1
            if depth<0:
                failures.append('unbalanced_parentheses')
        elif token=='.':
            failures.append('disconnected_fragment_literal')
        elif token=='*' or (token.startswith('[') and '*' in token):
            failures.append('legacy_or_untyped_dummy')
        elif token.startswith('[') and token.endswith(']'):
            match=PORT_RE.fullmatch(token)
            if token.startswith('[PORT_') and not match:
                failures.append('invalid_port_literal')
            if match:
                port=int(match.group(1))
                if not 1<=port<=64 or token!='[PORT_'+str(port)+']':
                    failures.append('invalid_port_id')
                neighbor_symbols=[]
                if pos>0 and lexical[pos-1] in BOND_TYPES:
                    neighbor_symbols.append(lexical[pos-1])
                if pos+1<len(lexical) and lexical[pos+1] in BOND_TYPES:
                    neighbor_symbols.append(lexical[pos+1])
                elif pos+2<len(lexical) and lexical[pos+1]=='(' and lexical[pos+2] in BOND_TYPES:
                    neighbor_symbols.append(lexical[pos+2])
                if len(neighbor_symbols)!=1:
                    failures.append('port_explicit_single_neighbor_bond')
                    kind=None
                else:
                    kind=BOND_TYPES[neighbor_symbols[0]]
                ports.append({'port':port,'fragment':index,'bond_type':kind,
                              'bond_symbols':neighbor_symbols})
            elif ':' in token:
                failures.append('mapped_real_atom_literal')
        elif token.isdigit() or (token.startswith('%') and token[1:].isdigit()):
            rings[token]+=1
    if depth!=0:
        failures.append('unbalanced_parentheses')
    if any(count%2 for count in rings.values()):
        failures.append('unpaired_ring_label')
    return ports

def token_report(ids,vocab):
    """Report token grammar only; retain raw failures, never repair/resample.

    vocab is the frozen VOCAB.json dict (or its ordered tokens list). ids may be
    a one-dimensional integer list or a tensor/array exposing tolist().
    Trailing PAD is removed for rendering, reported, and allowed; interior PAD
    is rejected. No graph/stereo reconstruction or validity inference occurs.
    """
    vocabulary=vocab['tokens'] if isinstance(vocab,dict) else list(vocab)
    if hasattr(ids,'tolist'):
        ids=ids.tolist()
    if not isinstance(ids,(list,tuple)):
        raise TypeError("ids must be one-dimensional")
    failures=[]; raw=[]
    for value in ids:
        if isinstance(value,bool) or not isinstance(value,int):
            failures.append('noninteger_token_id');continue
        if value<0 or value>=len(vocabulary):
            failures.append('out_of_range_token_id');continue
        raw.append(vocabulary[value])
    if len(raw)!=len(ids):
        failures.append('incomplete_token_decode')
    padding=0
    while raw and raw[-1]=='[PAD]':
        raw.pop();padding+=1
    if '[PAD]' in raw:
        failures.append('interior_pad')
    if '[UNK]' in raw:
        failures.append('unk_token')
    illegal=sorted(set(raw)&CONTROLS)
    if illegal:
        failures.append('nonmolecular_control_token')
    if len(raw)>1024:
        failures.append('sequence_over_1024')
    eos_count=raw.count('[EOS]')
    true_eos=bool(raw and raw[-1]=='[EOS]' and eos_count==1)
    if not true_eos:
        failures.append('missing_or_misplaced_true_eos')
    if not raw or raw[0]!='[BOS]' or raw.count('[BOS]')!=1:
        failures.append('bos_boundary')
    if len(raw)<4 or len(raw)<2 or raw[-2]!='[SEP]':
        failures.append('final_fragment_boundary')
    sequence=render_tokens(raw)
    try:
        lexical_tokens=tokenize_sequence(sequence,vocab)
        roundtrip=lexical_tokens==raw and render_tokens(lexical_tokens)==sequence
    except (ValueError,TypeError):
        roundtrip=False
    if not roundtrip:
        failures.append('token_string_roundtrip')
    fragments=[]; chunk=[]
    if raw and raw[0]=='[BOS]':
        body=raw[1:-1] if raw[-1]=='[EOS]' else raw[1:]
        for token in body:
            if token=='[SEP]':
                if not chunk:
                    failures.append('empty_fragment')
                fragments.append(''.join(chunk));chunk=[]
            elif token in {'[BOS]','[EOS]'}:
                failures.append('embedded_boundary')
            else:
                chunk.append(token)
        if chunk:
            failures.append('unterminated_fragment')
    all_ports=[]
    for index,fragment in enumerate(fragments):
        if fragment:
            all_ports.extend(_fragment_checks(fragment,index,failures))
    pairs={}; seen=set(); first_order=[]; frontier_passed=True
    for item in all_ports:
        port=item['port'];pairs.setdefault(port,[]).append(item)
        if port not in first_order:
            first_order.append(port)
    pair_passed=True
    for port,items in pairs.items():
        if len(items)!=2:
            failures.append('port_pair_count');pair_passed=False
        if any(item['bond_type'] is None for item in items):
            pair_passed=False
        if len(items)==2 and items[0]['bond_type']!=items[1]['bond_type']:
            failures.append('port_pair_bond_type_mismatch');pair_passed=False
    if first_order!=list(range(1,len(first_order)+1)):
        failures.append('port_first_occurrence_order');pair_passed=False
    if any(not 1<=port<=64 for port in pairs):
        pair_passed=False
    for index in range(len(fragments)):
        current={item['port'] for item in all_ports if item['fragment']==index}
        if index>0 and not current.intersection(seen):
            failures.append('nonconnected_fragment_order_lexical');frontier_passed=False
        seen.update(current)
    if any(name in failures for name in ('invalid_port_literal','invalid_port_id',
                                         'legacy_or_untyped_dummy','port_explicit_single_neighbor_bond')):
        pair_passed=False
    failures=list(dict.fromkeys(failures))
    return {
        'passed_token_checks':not failures,
        'true_eos':true_eos,
        'token_string_roundtrip':roundtrip,
        'port_pairs_passed':pair_passed,
        'failure_reasons':failures,
        'chemical_valid':None,
        'sequence':sequence,
        'n_tokens_nonpad':len(raw),
        'n_padding_tokens':padding,
        'n_fragments':len(fragments),
        'n_port_ids':len(pairs),
        'port_occurrences':all_ports,
        'frontier_order_lexical_passed':frontier_passed,
        'scope':'Lexical token/boundary/ring-parenthesis/explicit adjacent port bond checks only; no chemical graph, valence or stereochemistry validation.'
    }
