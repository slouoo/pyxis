"""Stereo-preserving full molecules and open-PORT search states.

Full molecules require authentic BOS...SEP EOS and completely paired PORTs.
Partial states are never scoreable molecules: unmatched attachment dummies are
retained. No API clears stereochemistry, caps dummy atoms, or inserts EOS.
"""
import hashlib
from collections import Counter
from pathlib import Path
from rdkit import Chem
from pyxis.search.runtime.identity_gate import IdentityError, graph_to_smiles, exact_graph
from . import codec_v2 as _source

FROZEN_CODEC = Path(_source.__file__).resolve()
FROZEN_CODEC_SHA256 = hashlib.sha256(FROZEN_CODEC.read_bytes()).hexdigest()
QualityError = _source.QualityError
tokenize = _source.tokenize
untokenize = _source.untokenize
def identity(mol):
    try:
        return graph_to_smiles(mol,allow_dummy=True)
    except IdentityError as error:
        raise QualityError("unsafe_identity:" + str(error)) from error


def _fragments(sequence, require_eos):
    if not isinstance(sequence, str):
        raise QualityError("sequence_type")
    fields = sequence.split(" ")
    if not fields or fields[0] != "[BOS]":
        raise QualityError("sequence_boundary")
    if fields == ["[BOS]"] and not require_eos:
        return []
    if require_eos:
        if len(fields) < 4 or fields[-2:] != ["[SEP]", "[EOS]"]:
            raise QualityError("sequence_boundary")
        body = fields[1:-1]
    else:
        if fields[-1] != "[SEP]" or "[EOS]" in fields:
            raise QualityError("partial_boundary")
        body = fields[1:]
    frags, chunk = [], []
    for token in body:
        if token == "[SEP]":
            if len(chunk) != 1:
                raise QualityError("fragment_boundary")
            frags.append(chunk[0])
            chunk = []
        elif token in ("[BOS]", "[EOS]"):
            raise QualityError("embedded_boundary")
        else:
            chunk.append(token)
    if chunk or not frags:
        raise QualityError("unterminated_fragment")
    # Exact tokenizer coverage excludes arbitrary whitespace/unregistered tokens.
    tokenize(sequence)
    return frags


def _assemble(sequence, require_eos):
    frags = _fragments(sequence, require_eos)
    if not frags:
        return None, {"terminal": False, "fragment_count": 0, "open_ports": [], "paired_ports": [], "scoreable": False}
    smiles = [_source.REP_PORT_RE.sub(lambda x: "[*:" + x.group(1) + "]", text) for text in frags]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise QualityError("fragment_parse")
    ports, seen = {}, set()
    for fi, mol in enumerate(mols):
        if len(Chem.GetMolFrags(mol)) != 1:
            raise QualityError("disconnected_fragment")
        current = set()
        for atom in mol.GetAtoms():
            atom.SetIntProp("_native_source_fragment", fi)
            atom.SetIntProp("_native_source_atom", atom.GetIdx())
            if atom.GetAtomicNum() == 0:
                port = atom.GetAtomMapNum()
                if not 1 <= port <= 64 or atom.GetDegree() != 1 or atom.GetIsotope() != 0:
                    raise QualityError("invalid_port")
                current.add(port)
                ports.setdefault(port, []).append(str(atom.GetBonds()[0].GetBondType()))
            elif atom.GetAtomMapNum():
                raise QualityError("mapped_real_atom")
        if fi > 0 and not current.intersection(seen):
            raise QualityError("nonconnected_fragment_order")
        seen.update(current)
    for port, bonds in ports.items():
        if len(bonds) > 2 or len(set(bonds)) != 1 or (require_eos and len(bonds) != 2):
            raise QualityError("port_pair_bond_mismatch")
    combined = Chem.Mol(mols[0])
    for mol in mols[1:]:
        combined = Chem.CombineMols(combined, mol)
    params = Chem.MolzipParams()
    params.label = Chem.MolzipLabel.AtomMapNumber
    try:
        joined = Chem.molzip(combined, params) if ports else Chem.Mol(combined)
        if joined is None:
            raise QualityError("molzip_none")
        Chem.SanitizeMol(joined)
        Chem.AssignStereochemistry(joined, cleanIt=True, force=True)
    except QualityError:
        raise
    except (ValueError, RuntimeError) as error:
        raise QualityError("molzip_or_sanitize:" + str(error)) from error
    if len(Chem.GetMolFrags(joined)) != 1:
        raise QualityError("unfinished_graph")
    unresolved = {port for port, bonds in ports.items() if len(bonds) == 1}
    actual = Counter(atom.GetAtomMapNum() for atom in joined.GetAtoms() if atom.GetAtomicNum() == 0)
    if actual != Counter({port: 1 for port in unresolved}):
        raise QualityError("partial_port_identity_changed")
    if require_eos and actual:
        raise QualityError("unfinished_graph")
    metadata = {"terminal": require_eos, "fragment_count": len(frags),
                "open_ports": sorted(unresolved), "paired_ports": sorted(set(ports) - unresolved),
                "scoreable": require_eos}
    return joined, metadata


def full(sequence):
    mol, metadata = _assemble(sequence, True)
    # Independently retain the frozen complete decoder as a graph/stereo check.
    frozen = _source.decode(sequence)
    if not exact_graph(mol,frozen):
        raise QualityError("frozen_full_stereo_disagreement")
    return mol, identity(mol)


def partial(sequence):
    if isinstance(sequence, str) and "[EOS]" in sequence.split(" "):
        return full(sequence)
    mol, metadata = _assemble(sequence, False)
    return mol, identity(mol) if mol is not None else None


def partial_metadata(sequence):
    terminal = isinstance(sequence, str) and "[EOS]" in sequence.split(" ")
    mol,metadata = _assemble(sequence, terminal)
    if terminal:
        full(sequence)
    elif mol is not None:
        identity(mol)
    return metadata


def is_complete(sequence):
    try:
        full(sequence)
        return True
    except (QualityError, ValueError, RuntimeError):
        return False


def partial_fingerprint_mol(sequence):
    mol, _ = partial(sequence)
    if mol is None:
        return None
    copied = Chem.Mol(mol)
    # PORT labels are attachment identities, not chemical distance features.
    # Retain dummies and their topology; do not alter the real search state.
    for atom in copied.GetAtoms():
        atom.SetAtomMapNum(0)
    return copied


def decode_state(sequence, ignored_clear_stereo=False):
    if ignored_clear_stereo:
        # Legacy caller parameter is intentionally ignored, never applied.
        pass
    return partial(sequence)


def prefix_from_tokens(tokens, tokenizer, k=None):
    if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
        raise QualityError("prefix_source_token_type")
    sentence = tokenizer.decode(tokens)
    mother, mother_identity = full(sentence)
    if tokens[-1] != tokenizer.eos_token_id or tokens.count(tokenizer.eos_token_id) != 1:
        raise QualityError("prefix_source_true_EOS")
    boundaries = [i + 1 for i, token in enumerate(tokens) if token == tokenizer.sep_token_id]
    m = len(boundaries)
    if not m:
        raise QualityError("prefix_source_no_SEP")
    cut = max(1, min(3, (m + 1) // 2)) if k is None else k
    if type(cut) is not int or not 1 <= cut <= min(3, m):
        raise QualityError("prefix_cut")
    prefix = tokens[:boundaries[cut - 1]]
    if not len(prefix) < len(tokens) or tokenizer.eos_token_id in prefix:
        raise QualityError("prefix_not_shorter")
    prefix_sentence = tokenizer.decode(prefix)
    mol, canonical = partial(prefix_sentence)
    metadata = partial_metadata(prefix_sentence)
    if mol is None or canonical == mother_identity:
        raise QualityError("prefix_not_distinct")
    return {"tokens": prefix, "sentence": prefix_sentence, "canonical": canonical,
            "mother_canonical": mother_identity, "cur_step": cut,
            "max_steps": 10, "effective_max_split_depth": 10 - cut, **metadata}


def codec_provenance():
    return {"frozen_codec": str(FROZEN_CODEC), "frozen_codec_sha256": FROZEN_CODEC_SHA256,
            "full_requires_authentic_EOS": True, "partial_retains_open_PORT": True,
            "stereochemistry_cleared": False, "unmatched_ports_capped": False}
