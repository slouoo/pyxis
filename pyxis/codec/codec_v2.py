import re, hashlib, random, json
from functools import lru_cache
from pyxis.config import SERVER_VOCAB
from collections import Counter
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')
TOKEN_RE=re.compile(r'(\[[^\]]+\]|Br?|Cl?|Si|Se|Na|Li|Mg|Ca|Al|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|\*|\$|%[0-9]{2}|[0-9])')
PORT_RE=re.compile(r'\[\*:([0-9]+)\]')
REP_PORT_RE=re.compile(r'\[PORT_([0-9]+)\]')
ALLOWED={1,5,6,7,8,9,14,15,16,17,35,53}
TAUT=rdMolStandardize.TautomerEnumerator()
UNCHARGER=rdMolStandardize.Uncharger()
class QualityError(ValueError): pass

def identity(m):
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)

def prepare_mother(m):
    if m is None: raise QualityError('sdf_parse_failed')
    if len(m.GetStereoGroups()): raise QualityError('unsupported_enhanced_stereo')
    for a in m.GetAtoms():
        if a.GetChiralTag() not in (Chem.ChiralType.CHI_UNSPECIFIED,Chem.ChiralType.CHI_TETRAHEDRAL_CW,Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            raise QualityError('unsupported_atom_stereo')
        if a.GetAtomicNum() not in ALLOWED: raise QualityError('unsupported_element')
        if a.HasQuery(): raise QualityError('query_atom')
        if a.GetNumRadicalElectrons(): raise QualityError('radical_atom')
    for b in m.GetBonds():
        if b.HasQuery(): raise QualityError('query_bond')
        if b.GetBondType() not in (Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC): raise QualityError('unsupported_bond')
        if b.GetStereo() not in (Chem.BondStereo.STEREONONE,Chem.BondStereo.STEREOANY,Chem.BondStereo.STEREOZ,Chem.BondStereo.STEREOE,Chem.BondStereo.STEREOCIS,Chem.BondStereo.STEREOTRANS): raise QualityError('unsupported_bond_stereo')
    for x in Chem.FindPotentialStereo(m):
        if x.type not in (Chem.StereoType.Atom_Tetrahedral,Chem.StereoType.Bond_Double): raise QualityError('unsupported_potential_stereo')
    if len(Chem.GetMolFrags(m))!=1: raise QualityError('multiple_components')
    if not any(a.GetAtomicNum()==6 for a in m.GetAtoms()): raise QualityError('no_carbon')
    n=m.GetNumHeavyAtoms()
    if n<10: raise QualityError('too_few_heavy_atoms')
    if n>80: raise QualityError('too_many_heavy_atoms')
    m=Chem.RemoveHs(Chem.Mol(m))
    for a in m.GetAtoms(): a.SetAtomMapNum(0)
    s=identity(m)
    canonical=Chem.MolFromSmiles(s)
    if canonical is None or identity(canonical)!=s: raise QualityError('canonical_roundtrip_failed')
    return canonical,s

def cut_pairs(m):
    tail=Chem.Mol(m)
    for a in tail.GetAtoms(): a.SetIntProp('_sl_orig',a.GetIdx())
    pairs=[]
    for _ in range(65):
        brics=list(BRICS.FindBRICSBonds(tail))
        if not brics: return pairs
        choices=sorted((tail.GetBondBetweenAtoms(*x[0]).GetIdx(),x[0]) for x in brics)
        idx,(u,v)=choices[0]
        a,b=tail.GetAtomWithIdx(u),tail.GetAtomWithIdx(v)
        if not (a.HasProp('_sl_orig') and b.HasProp('_sl_orig')): raise QualityError('brics_dummy_cut')
        pair=(a.GetIntProp('_sl_orig'),b.GetIntProp('_sl_orig'))
        ob=m.GetBondBetweenAtoms(*pair)
        if ob.GetStereo() not in (Chem.BondStereo.STEREONONE,Chem.BondStereo.STEREOANY): raise QualityError('specified_ez_bond_cut')
        pairs.append(pair)
        if len(pairs)>64: raise QualityError('too_many_ports')
        broken=Chem.FragmentOnBonds(tail,[idx],dummyLabels=[(0,0)])
        parts=Chem.GetMolFrags(broken,asMols=True,sanitizeFrags=True)
        if len(parts)!=2: raise QualityError('cut_not_bridge')
        tail=parts[1]
    raise QualityError('recursive_cut_limit')

def fragment_mother(m,pairs):
    if not pairs: return [Chem.Mol(m)]
    inds=[m.GetBondBetweenAtoms(*p).GetIdx() for p in pairs]
    broken=Chem.FragmentOnBonds(m,inds,dummyLabels=[(i+1,i+1) for i in range(len(pairs))])
    for a in broken.GetAtoms():
        if a.GetAtomicNum()==0:
            p=a.GetIsotope(); a.SetIsotope(0); a.SetAtomMapNum(p)
    return list(Chem.GetMolFrags(broken,asMols=True,sanitizeFrags=True))


@lru_cache(maxsize=1)
def _fixed_tokens():
    return frozenset(json.loads(SERVER_VOCAB.read_text(encoding="utf-8"))["tokens"])


def tokenize(sequence, fixed_tokens=None):
    if fixed_tokens is None:
        fixed_tokens = _fixed_tokens()
    parts=sequence.split(' ')
    tokens=[]
    for p in parts:
        if p in ('[BOS]','[SEP]','[EOS]'): tokens.append(p); continue
        t=TOKEN_RE.findall(p)
        if ''.join(t)!=p: raise QualityError('token_coverage')
        for atom in t:
            if atom in fixed_tokens: tokens.append(atom)
            elif atom.startswith("[") and atom.endswith("]"):
                if any(ch not in fixed_tokens for ch in atom): raise QualityError("unencodable_atom_literal")
                tokens.extend(list(atom))
            else: raise QualityError("unencodable_token")
    return tokens

def untokenize(tokens):
    out=[]; chunk=[]
    for t in tokens:
        if t in ('[BOS]','[SEP]','[EOS]'):
            if chunk: out.append(''.join(chunk)); chunk=[]
            out.append(t)
        else: chunk.append(t)
    if chunk: out.append(''.join(chunk))
    return ' '.join(out)

def decode(sequence):
    fields=sequence.split(' ')
    if len(fields)<4 or fields[0]!='[BOS]' or fields[-1]!='[EOS]' or fields[-2]!='[SEP]': raise QualityError('sequence_boundary')
    frags=[]; chunk=[]
    for p in fields[1:-1]:
        if p=='[SEP]':
            if len(chunk)!=1: raise QualityError('fragment_boundary')
            frags.append(chunk[0]); chunk=[]
        elif p in ('[BOS]','[EOS]'): raise QualityError('embedded_boundary')
        else: chunk.append(p)
    if chunk: raise QualityError('unterminated_fragment')
    smiles=[REP_PORT_RE.sub(lambda x:'[*:'+x.group(1)+']',s) for s in frags]
    mols=[Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols): raise QualityError('fragment_parse')
    ports={}; seen=set()
    for fi,m in enumerate(mols):
        if len(Chem.GetMolFrags(m))!=1: raise QualityError('disconnected_fragment')
        fp=set()
        for a in m.GetAtoms():
            if a.GetAtomicNum()==0:
                p=a.GetAtomMapNum()
                if not (1<=p<=64) or a.GetDegree()!=1 or a.GetIsotope()!=0: raise QualityError('invalid_port')
                fp.add(p)
                ports.setdefault(p,[]).append(str(a.GetBonds()[0].GetBondType()))
            elif a.GetAtomMapNum(): raise QualityError('mapped_real_atom')
        if fi>0 and not (fp & seen): raise QualityError('nonconnected_fragment_order')
        seen.update(fp)
    for p,bt in ports.items():
        if len(bt)!=2 or bt[0]!=bt[1]: raise QualityError('port_pair_bond_mismatch')
    combined=mols[0]
    for m in mols[1:]: combined=Chem.CombineMols(combined,m)
    params=Chem.MolzipParams(); params.label=Chem.MolzipLabel.AtomMapNumber
    joined=Chem.molzip(combined,params) if ports else Chem.Mol(combined)
    if joined is None: raise QualityError('molzip_none')
    Chem.SanitizeMol(joined)
    if any(a.GetAtomicNum()==0 for a in joined.GetAtoms()) or len(Chem.GetMolFrags(joined))!=1: raise QualityError('unfinished_graph')
    return joined

def encode_view(m,pairs,seed=None):
    frags=fragment_mother(m,pairs)
    portowners={}
    for i,f in enumerate(frags):
        for a in f.GetAtoms():
            if a.GetAtomicNum()==0: portowners.setdefault(a.GetAtomMapNum(),[]).append(i)
    adj=[set() for _ in frags]
    for owners in portowners.values():
        if len(owners)!=2: raise QualityError('encoding_port_count')
        u,v=owners; adj[u].add(v); adj[v].add(u)
    rng=random.Random(seed or 0)
    start=0 if seed is None else rng.randrange(len(frags))
    order=[start]; remaining=set(range(len(frags)))-{start}
    while remaining:
        frontier=sorted(set.union(*(adj[x] for x in order)) & remaining)
        if not frontier: raise QualityError('fragment_graph_disconnect')
        x=frontier[0] if seed is None else rng.choice(frontier)
        order.append(x); remaining.remove(x)
    rendered=[]
    for i in order:
        f=frags[i]
        if seed is None:
            s=Chem.MolToSmiles(f,canonical=True,isomericSmiles=True,allBondsExplicit=True)
        else:
            perm=list(range(f.GetNumAtoms())); rng.shuffle(perm)
            f=Chem.RenumberAtoms(f,perm)
            s=Chem.MolToSmiles(f,canonical=False,isomericSmiles=True,allBondsExplicit=True)
        rendered.append(s)
    portmap={}
    def replace(match):
        p=int(match.group(1))
        if p not in portmap: portmap[p]=len(portmap)+1
        return '[PORT_'+str(portmap[p])+']'
    rendered=[PORT_RE.sub(replace,s) for s in rendered]
    seq='[BOS] '+' [SEP] '.join(rendered)+' [SEP] [EOS]'
    tokens=tokenize(seq)
    if len(tokens)>1024: raise QualityError('too_many_tokens')
    if untokenize(tokens)!=seq: raise QualityError('token_text_roundtrip')
    if identity(decode(seq))!=identity(m): raise QualityError('stereo_or_graph_roundtrip')
    return seq,tokens

def split_keys(m):
    f=Chem.Mol(m); Chem.RemoveStereochemistry(f)
    for a in f.GetAtoms(): a.SetIsotope(0); a.SetAtomMapNum(0)
    f=Chem.RemoveHs(f)
    f=UNCHARGER.uncharge(f)
    f=TAUT.Canonicalize(f)
    f=Chem.RemoveHs(f)
    Chem.RemoveStereochemistry(f)
    fam=Chem.MolToSmiles(f,canonical=True,isomericSmiles=False)
    scaffold=MurckoScaffold.GetScaffoldForMol(f)
    sk=Chem.MolToSmiles(scaffold,canonical=True,isomericSmiles=False) if scaffold.GetNumAtoms() else ''
    group='scaffold:'+sk if sk else 'acyclic-family:'+fam
    bucket=int.from_bytes(hashlib.sha256(('SLGPT-v1-split:'+group).encode()).digest()[:8],'big')%10000
    split='train' if bucket<9000 else 'validation' if bucket<9500 else 'test'
    return fam,sk,group,split

def process_record(task):
    record_idx,block=task
    sid=block.split('\n',1)[0].strip()
    try:
        mol=Chem.MolFromMolBlock(block.split('M  END',1)[0]+'M  END\n',sanitize=True,removeHs=False,strictParsing=True) if 'M  END' in block else None
        m,s=prepare_mother(mol)
        pairs=cut_pairs(m)
        seq,tokens=encode_view(m,pairs)
        fam,sk,group,split=split_keys(m)
        return {'ok':True,'record_idx':record_idx,'source_id':sid,'identity':s,'source_block_sha256':hashlib.sha256(block.encode()).hexdigest(),'cuts':pairs,'canonical_view':seq,'n_tokens':len(tokens),'n_heavy':m.GetNumHeavyAtoms(),'n_fragments':len(pairs)+1,'n_specified_tetrahedral':sum(a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()),'n_explicit_unknown_bond_source':sum(b.GetStereo()==Chem.BondStereo.STEREOANY for b in mol.GetBonds()),'n_specified_ez':sum(b.GetStereo() not in (Chem.BondStereo.STEREONONE,Chem.BondStereo.STEREOANY) for b in m.GetBonds()),'has_isotope':any(a.GetIsotope() for a in m.GetAtoms()),'has_charge':any(a.GetFormalCharge() for a in m.GetAtoms()),'family':fam,'scaffold':sk,'split_group':group,'split':split,'selection_key':hashlib.sha256(('SLGPT-v1-select:'+s).encode()).hexdigest()}
    except Exception as e:
        return {'ok':False,'record_idx':record_idx,'source_id':sid,'reason':str(e) if isinstance(e,QualityError) else type(e).__name__+':'+str(e)[:200],'source_block_sha256':hashlib.sha256(block.encode()).hexdigest()}
