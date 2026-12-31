# Pyxis: Decoupled Leaf-Level Gating for Synthesizable Structure-Based Fragment Tree Search

<p align="center">
  <img src="assets/fig1_pyxis_overview.png" alt="Pyxis Overview and Closed-Loop Workflow" width="100%">
</p>

**Figure 1.** StereoLinkGPT preserves stereochemistry across two BRICS fragment traversals, while target-specific LoRA adapters guide proposals and depth-delayed Monte Carlo tree search (MCTS) postpones property penalties during early growth. At each leaf, an oracle-free, three-tier gate screens **K = 12** completions, records the choice before docking, and passes the selected molecule to the docking oracle for feedback.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![RDKit](https://img.shields.io/badge/RDKit-2F7164)
[![License MIT](https://img.shields.io/badge/License-MIT-365478)](LICENSE)

## Key Highlights

- **BRICS and gating work together.** Combining fragment search with leaf-level gating raised the strict hit rate from **9.82% to 17.96%** while maintaining the docking pass rate.
- **Quality and chemical breadth.** Across five benchmark targets, ten cross-family targets and matched-budget controls at 7,096 evaluations, Pyxis achieved the highest medicinal-chemistry structural quality (**95.0%**), the broadest coverage of retrosynthetically solvable series (**28.2 per target**) and the strongest recovery of bioactive neighbors among prioritized candidates.
- **Traceable pre-docking decisions.** Proposal logs retain candidate predictions and the selected index, so each choice can be compared with alternatives before examining docking outcomes.
- **Limits of transfer.** Cross-framework controls show when optimizing an empirical synthetic accessibility (SA) score distorts selection. Assess transfer by comparing SA with independent retrosynthesis outcomes for each generator.

## Repository Structure

```text
pyxis/
├── pyxis/          BRICS codec, StereoLinkGPT, LoRA, search, docking and gate plugin
├── benchmarks/     Baseline adapters and controlled studies
├── evaluation/     Benchmark metrics, ablations, recovery and retrosynthesis
├── figures/        Manuscript panels, palettes and export utilities
├── receptors/      Receptor filenames and target-specific reference scores
├── assets/         Homepage artwork
└── tests/          Regression tests with local fixtures
```

## Installation

```bash
git clone https://github.com/slouoo/pyxis.git
cd pyxis
conda env create -f environment.yml
conda activate pyxis
pip install -e .
```

## Quickstart & Plugin Usage

Run the tests from the repository root. They use synthetic scores and temporary files and require no trained checkpoints or live docking service.

```bash
pytest tests/
```

### Gate proposals from an existing generator

Create one plugin per target and reuse it across batches. The generator supplies the candidates, and `k_select` controls how many advance to docking.

```python
from pyxis import PluginConfig, PyxisLeafGatePlugin

gate = PyxisLeafGatePlugin(PluginConfig(seed=42))
proposals = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"]
selected, trace = gate.select_candidates(proposals, k_select=1, cur_step=4)
print(selected, trace)

# After docking, feed the measured results back into the same plugin.
# gate.observe([{"smiles": selected[0], "status": "ok", "docking_affinity": score}])
```

### Search one target

Use Linux for the search runner, which uses a multiprocessing `fork` pool. Prepare the Zenodo assets below and set `PYXIS_QVINA` to the QVina02 executable if it is outside `bin/qvina02`.

```bash
python -m pyxis.search.runner --targets parp1 --seed 42 \
  --arms part1_v23_feasible_gated --success-target 3000 \
  --workers 4 --output-root results/parp1
```

Inspect `results/parp1/part1_v23_feasible_gated/parp1/seed42/evaluation/scores.jsonl` alongside the selection events in `evaluation/proposals/`.

## Reproducing Benchmarks, Controlled Studies & Figures

Download the study assets from the Pyxis Zenodo record and preserve the archive hierarchy. Set overrides before importing Pyxis.

| Location | Contents |
| --- | --- |
| `PYXIS_DATA_DIR` (default `data/`) | `VOCAB.json`, training data under `dataset/train/` and benchmark inputs |
| `PYXIS_RECEPTOR_DIR` (default `receptors/`) | Lowercase PDBQT files directly under this directory, as listed in the [receptor manifest](receptors/README.md) |
| `PYXIS_MODEL_DIR` (default `models/`) | `native_best.pt` and target runs under `{benchmark5,extra10}/hv384_pareto128/<target>/<seed>/`, each containing `adapter_group_0511.pt`, `scores.jsonl` and `trajectories.jsonl` |

Run the commands below from the checkout. The examples use local paths for archived inputs. The three-seed analysis requires all study arms and targets for seeds 42, 43 and 44. The matched-budget evaluator reads fixed paths under `results/` and `data/`, including `results/matched_budget_7096/unified_runs/`, the active library and the ChEMBL ring reference.

| Task | Command |
| --- | --- |
| Run the Graph GA plugin baseline with the GEAM runtime and ZINC input | `python -m benchmarks.baselines.run_graph_ga_plugin --mode pyxis_plugin --target parp1 --seed 42 --zinc-csv data/zinc.csv --output-root results/graph_ga` |
| Analyze the schedule × gate factorial study | `python -m benchmarks.controlled_studies.analyze_schedule_gate_2x2 --manifest-csv data/manifest.csv --stage03-root results/stage03 --out-dir results/factorial` |
| Score the matched-budget controls | `python -m evaluation.eval_matched_budget_7096` |
| Aggregate three-seed ablations | `python -m evaluation.eval_ablation_3seed --runs-dir results/ablations --seeds 42 43 44 --out-dir results/metrics` |
| Export the styled overview from the source SVG | `python -m figures.fig1_overview --input-svg data/fig1_overview.svg --out-dir outputs/figures --skip-render` |

## Citation & License

Use this provisional citation until the publication details are available.

```bibtex
@misc{lou2026pyxis,
  author = {Lou, Shang and others},
  title  = {{Pyxis}: Decoupled Leaf-Level Gating for Synthesizable Structure-Based Fragment Tree Search},
  year   = {2026},
  url    = {https://github.com/slouoo/pyxis}
}
```

Pyxis is released under the [MIT License](LICENSE).
