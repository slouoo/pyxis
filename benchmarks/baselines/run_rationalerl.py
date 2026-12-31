"""Docking-guided rationale selection and fine-tuning of Jin et al.'s AtomVGNN."""
import argparse
import math
import random
import sys
from pathlib import Path

import torch
from rdkit import Chem, rdBase
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

from benchmarks.baselines.extra_pool import DockingRun
from benchmarks.baselines.zinc_docking import arguments, docking_fitness, shuffled_zinc


def valid_mol(smiles, low, high):
    if not smiles or "." in smiles or "*" in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None and low <= mol.GetNumHeavyAtoms() <= high:
        return mol
    return None


def zinc_seeds(args, count):
    candidates = {}
    for raw in shuffled_zinc(args.zinc_csv):
        mol = valid_mol(raw, 12, 26)
        if mol is not None:
            candidates[Chem.MolToSmiles(mol)] = Chem.RDKFingerprint(mol)
        if len(candidates) >= 4 * count:
            break
    if not candidates:
        raise ValueError("No eligible ZINC seed molecules")
    picks = MaxMinPicker().LazyBitVectorPick(list(candidates.values()), len(candidates),
                                             min(count, len(candidates)), seed=args.seed)
    smiles = list(candidates)
    return [smiles[i] for i in picks]


def rationales(smiles, vocab):
    from fuseprop.chemutils import extract_subgraph

    mol = Chem.MolFromSmiles(smiles)
    groups = [mol.GetSubstructMatch(MurckoScaffold.GetScaffoldForMol(mol))]
    cuts = [mol.GetBondBetweenAtoms(i, j).GetIdx() for (i, j), _ in BRICS.FindBRICSBonds(mol)]
    if cuts:
        groups.extend(Chem.GetMolFrags(Chem.FragmentOnBonds(mol, cuts, addDummies=False)))
    for atoms in groups:
        if not 8 <= len(atoms) <= 18:
            continue
        if any((a.GetSymbol(), a.GetFormalCharge()) not in vocab.vmap
               for a in (mol.GetAtomWithIdx(i) for i in atoms)):
            continue
        # Upstream extract_subgraph calls SetAtomMapNum(1) on cut-boundary atoms.
        # IncGraph.add_mol queues every positive atom map for AtomVGNN.decode.
        try:
            fragment, roots = extract_subgraph(smiles, atoms)
        except (ValueError, RuntimeError):
            continue
        if fragment and "." not in fragment and 1 <= len(roots) <= 2:
            yield fragment


def finetune(model, optimizer, pairs, vocab, batch_size):
    from fuseprop import MoleculeDataset

    random.shuffle(pairs)
    dataset = MoleculeDataset(pairs, vocab, min(batch_size, 4))
    model.train()
    updates = 0
    for i in range(len(dataset)):
        optimizer.zero_grad(set_to_none=True)
        try:
            batch = dataset[i]
            if batch is None:
                continue
            loss = model(*batch, beta=0.3)[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0, error_if_nonfinite=True)
        except Exception as exc:
            print(f"Skipping incompatible training batch {i}: {exc}", flush=True)
            continue
        optimizer.step()
        updates += 1
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return updates


def optimize(args, model, run, vocab):
    seeds = zinc_seeds(args, min(160, run.remaining))
    records = run.score(seeds, stage="rationalerl_init", step=0)
    hits = sorted((r for r in records if r["status"] == "ok"), key=docking_fitness, reverse=True)
    stats = {r: [0.0, 0] for hit in hits[:40] for r in rationales(hit["smiles"], vocab)}
    seen = set(seeds)
    epoch = 0
    if run.remaining and not stats:
        raise ValueError("The top docked ZINC seeds yielded no eligible attachment sites")
    if run.remaining:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    while run.remaining:
        epoch += 1
        weights = [0.05 + total / max(n, 1) for total, n in stats.values()]
        sampled = random.choices(list(stats), weights=weights, k=3 * args.batch_size)
        unseen = {}
        with torch.no_grad(), rdBase.BlockLogs():
            for i in range(0, len(sampled), args.batch_size):
                chunk = sampled[i:i + args.batch_size]
                for root, raw in zip(chunk, model.decode(chunk), strict=True):
                    mol = valid_mol(raw, 6, 45)
                    if mol is not None:
                        smi = Chem.MolToSmiles(mol)
                        if smi not in seen:
                            unseen.setdefault(smi, root)
        scored = run.score(list(unseen), stage="rationalerl", step=epoch)
        pool = []
        for rec in scored:
            smi = rec["input_smiles"]
            seen.add(smi)
            root = unseen[smi]
            fitness = docking_fitness(rec)
            stats[root][0] += fitness
            stats[root][1] += 1
            if rec["status"] == "ok":
                pool.append((fitness, root, smi))
        top = sorted(pool, reverse=True)[:math.ceil(0.3 * len(pool))]
        for _, _, smi in top[:4]:
            for root in rationales(smi, vocab):
                stats.setdefault(root, [0.0, 0])
        updates = finetune(model, optimizer, [(r, s) for _, r, s in top], vocab, args.batch_size)
        print(f"[rationalerl/{args.target}] epoch {epoch}, {run.budget - run.remaining}/{run.budget}"
              f" docked, {updates} training updates", flush=True)
    run.finish(method="RationaleRL_ICML2020", epochs=epoch)


def main():
    parser = arguments(__doc__)
    parser.set_defaults(dock_workers=10)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    with DockingRun(root=args.output_root, arm="rationalerl", target=args.target, seed=args.seed,
                    budget=args.budget, workers=args.dock_workers, runtime=args.runtime,
                    python=args.python) as run:
        if run.completed:
            return
        sys.path.insert(0, str(args.repo))
        torch.cuda.set_device(args.gpu)
        from fuseprop import AtomVGNN, common_atom_vocab

        random.seed(args.seed)
        torch.manual_seed(args.seed)
        margs = argparse.Namespace(atom_vocab=common_atom_vocab, rnn_type="LSTM", hidden_size=400,
                                   embed_size=400, batch_size=args.batch_size, latent_size=20,
                                   depth=10, diter=3, dropout=0.0)
        model = AtomVGNN(margs).cuda()
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False))
        optimize(args, model.eval(), run, common_atom_vocab)


if __name__ == "__main__":
    main()
