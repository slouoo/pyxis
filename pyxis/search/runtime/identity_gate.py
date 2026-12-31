"""Fail-closed molecule-to-string identity gate; no stereo removal or fallback."""
from rdkit import Chem
class IdentityError(ValueError):pass
_ATOM_PROPERTY='_D3_exact_identity_atom_inventory_v1'
def _labelled_copy(mol):
 m=Chem.Mol(mol)
 for a in m.GetAtoms():
  a.SetProp(_ATOM_PROPERTY,str((a.GetAtomicNum(),a.GetIsotope(),a.GetFormalCharge(),a.GetNumRadicalElectrons(),a.GetTotalNumHs(includeNeighbors=True),a.GetAtomMapNum())))
 return m
def exact_graph(left,right):
 if left is None or right is None:return False
 if left.GetNumAtoms()!=right.GetNumAtoms() or left.GetNumBonds()!=right.GetNumBonds():return False
 l,r=_labelled_copy(left),_labelled_copy(right)
 p=Chem.SubstructMatchParameters();p.useChirality=True;p.useEnhancedStereo=True;p.atomProperties=[_ATOM_PROPERTY]
 return bool(l.HasSubstructMatch(r,p) and r.HasSubstructMatch(l,p))
def graph_to_smiles(mol,allow_dummy=False,allow_disconnected=False):
 if mol is None or mol.GetNumAtoms()==0:raise IdentityError('empty_graph')
 if not allow_dummy and any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):raise IdentityError('dummy_graph')
 if not allow_disconnected and len(Chem.GetMolFrags(mol))!=1:raise IdentityError('disconnected_graph')
 first=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
 parsed=Chem.MolFromSmiles(first)
 if not exact_graph(mol,parsed):raise IdentityError('serialize_parse_stereo_or_graph_change')
 second=Chem.MolToSmiles(parsed,canonical=True,isomericSmiles=True)
 reparsed=Chem.MolFromSmiles(second)
 if second!=first or not exact_graph(parsed,reparsed):raise IdentityError('nonfixed_canonical_or_graph_change')
 return first
def smiles_to_stable_identity(smiles,allow_dummy=False,allow_disconnected=False):
 if not isinstance(smiles,str) or not smiles:raise IdentityError('empty_smiles')
 mol=Chem.MolFromSmiles(smiles)
 if mol is None:raise IdentityError('unparseable_smiles')
 return graph_to_smiles(mol,allow_dummy,allow_disconnected)
