"""FREED (Yang et al., NeurIPS 2021) static fragment-assembly SAC using GEAM's SAC code."""
from benchmarks.baselines.run_geam_hz import replace_once, run_cli


def _replace_section(source: str, first: str, following: str, replacement: str = "") -> str:
    """Replace up to, but excluding, the next verified SAC statement."""
    if source.count(first) != 1 or source.count(following) != 1:
        raise ValueError(f"Unexpected GEAM SAC source between {first.strip()!r} and {following.strip()!r}")
    start = source.index(first)
    end = source.index(following, start + len(first))
    return source[:start] + replacement + source[end:]


def static_sac_source(source: str) -> str:
    """Remove the FGIB and Graph GA paths from a private copy of model/sac.py."""
    # Omit the GA population and FGIB checkpoint initialization, and the whole motif extractor.
    source = _replace_section(source, "        self.population_size = args.population_size\n",
                              "        self.t = 0\n", "        self.max_vocab_update = 0\n\n")
    source = _replace_section(source, "    def update_vocab(self, mol_list, scores_list):\n",
                              "    def compute_loss_q(self, data):\n")

    # Keep the SAC episode reset, replay reward assignment, CSV writer and stopping condition.
    source = _replace_section(source, "                # GA reproduce\n",
                              "            if self.t > 1 and self.t % self.docking_every == 0 and self.env.smile_list != []:\n")
    source = _replace_section(source, "                    mols = [Chem.MolFromSmiles(s) for s in self.env.smile_list]\n",
                              "                    num_generated += n_reward\n")
    for line in (
        "                self.env.smile_list += self.ga_smiles_list",
        "                        self.ga_smiles_list = []",
        "                    self.ga_smiles_list = []",
        "from utils_ga.ga import reproduce",
        "from utils_fgib.utils import get_load_model, get_sanitize_error_frags",
        "from utils_fgib.data import get_graph",
        "from torch_geometric.data import Batch",
        "from collections import defaultdict",
        "from rdkit import Chem",
    ):
        source = replace_once(source, "\n" + line + "\n", "\n")
    return source


def main():
    run_cli("freed", "freed_static_sac_from_geam_codebase", patch_sac=static_sac_source,
            extra_options=("--max_vocab_update", "0"))


if __name__ == "__main__":
    main()
