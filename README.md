# Dexterous Articulating Microrobots from Geometrically Defined Microtiles: Monte Carlo code

This repository contains the Monte Carlo simulation code and the simulation results used in:

> K. M. Kreienbrink, C. C. Kemper, R. R. Raj, K. A. Hawkins, C. W. Shields IV. *Dexterous Articulating Microrobots from Geometrically Defined Microtiles.* [Journal, year, DOI — to be added]

The code predicts how a chain of magnetically assembled microtiles (squares, triangles, kites and convex squares) folds when the assembly field is removed. It validates those predictions against experimentally observed microrobots and uses the validated model to study how subunit shape changes folding. It extends the cube-only model from Kemper et al., *Advanced Intelligent Systems* **7**, 2500222 (2025).

---

## Contents

```
.
├── New_Shapes_Tutorial_Notebook.ipynb   Start here: step-by-step walkthrough of the whole pipeline
├── New_Shapes_Tutorial_Functions.py     All simulation and analysis functions (imported as `mc`)
├── validation_structures.py             The 20 experimentally observed microrobots used for validation
├── full_validation.py                   Bayesian optimization of the simulation settings (paper run)
├── full_megasims.py                     Shape-composition sweep, its analysis and the ΔRg plot
└── Simulation Results/
    ├── Shapes_validation/
    │   ├── experimental_validation_10-2-2026_history.csv
    │   └── experimental_validation_10-2-2026_per_structure.csv
    ├── shape_sweep_{t,k,cs30,cs45,cs75}_results.csv
    └── analyzed_shape_sweep_{t,k,cs30,cs45,cs75}_results.csv
```

### Code

| File | What it is |
|---|---|
| `New_Shapes_Tutorial_Notebook.ipynb` | A tutorial that runs every stage of the pipeline on small examples: building a chain, rotating hinges, computing the magnetic energy, running Monte Carlo folding, clustering the folded states, validating against experiments, running and analyzing a shape-composition sweep, and computing pair energies with the strip-charge model. Simulation counts are reduced so it runs in minutes; the values used for the paper are noted next to each setting. |
| `New_Shapes_Tutorial_Functions.py` | Every function the pipeline uses, grouped into nine stages in the order they are used (see the header of the file for a map and a vocabulary list). Import it with `import New_Shapes_Tutorial_Functions as mc`. |
| `validation_structures.py` | The 20 microrobots observed in experiments: each entry gives the subunit sequence (`shapes`), the measured hinge angles, the measured overlap at each rigid junction and the matching tolerance (±20° per hinge). |
| `full_validation.py` | Reruns or reloads the Bayesian optimization that found the single set of 12 simulation settings used throughout the paper (16 tuning structures, 4 held-out structures, 250 evaluations). |
| `full_megasims.py` | Reruns or reloads the shape-composition sweep: 10-subunit microrobots in which squares are replaced one at a time by another shape, 50 random sequences per composition, then measures the compaction (ΔRg) of every fold and plots ΔRg against composition. |

### Data (`Simulation Results/`)

| File | Contents | Used for |
|---|---|---|
| `Shapes_validation/experimental_validation_10-2-2026_history.csv` | One row per parameter set evaluated during the Bayesian optimization, with its score and the number of training structures reproduced. | The optimized simulation settings (`mc.optimal_parameters` reads them from this file); Table S3, Figure S18 |
| `Shapes_validation/experimental_validation_10-2-2026_per_structure.csv` | Final high-precision check of the optimized settings: one row per experimental structure, with its match probability and whether it was a training or held-out structure. | Figure 3C, Figure S19 |
| `shape_sweep_<shape>_results.csv` | Raw composition sweep for one shape (`t` triangle, `k` kite, `cs30`/`cs45`/`cs75` convex squares). One row per simulated microrobot: its sequence, the representative hinge angles of each folded state and the probability of each state. | Input to the analysis step |
| `analyzed_shape_sweep_<shape>_results.csv` | The same rows plus measured quantities for every folded state (radius of gyration, ΔRg, end-to-end distance, symmetry) and their probability-weighted averages. | Figure 4A |

The CSV files store lists and dictionaries as JSON text. Load them with `mc.load_mainframe(path)` rather than `pandas.read_csv` so these columns come back as Python objects.

---

## Installation

The code is plain Python; no compilation is needed.

```bash
pip install numpy scipy pandas matplotlib shapely scikit-learn scikit-optimize tabulate
```

The notebook was last run with Python 3.13. Keep all files in the same folder layout as in this repository, and run the notebook and scripts **from the repository's top folder** so that the `Simulation Results/...` paths resolve.

---

## How to use

### 1. Learn the pipeline (minutes)

Open `New_Shapes_Tutorial_Notebook.ipynb` and run it top to bottom. Each section explains one stage and calls the corresponding functions from `New_Shapes_Tutorial_Functions.py`. Section 6 reloads the paper's optimized settings from `Simulation Results/Shapes_validation/`, and Section 8 plots the saved sweep results, so no long runs are needed.

To simulate your own microrobot, build a `shapes` dictionary such as

```python
shapes = {'shape 1': ['s', 'A', 10], 'shape 2': ['t', 'B', 10], 'shape 3': ['cs45', 'A', 10]}
```

where each entry is `[type, orientation, side length in µm]`. Types are `s` (square), `t` (triangle), `k` (kite) and `cs30`, `cs45`, `cs75` (convex squares). Orientation `A` places the particle below the chain line and `B` above it. Then follow Sections 1–5 of the notebook.

### 2. Reproduce the paper's figures from the saved results (under a minute)

Both scripts only reload saved results and redraw figures by default:

```bash
python full_validation.py    # validation report figures -> Simulation Results/Shapes_validation/figures_.../
python full_megasims.py      # ΔRg vs. composition plot -> Simulation Results/fig5_drg.png  (Figure 4A in the paper)
```

### 3. Rerun the simulations (hours to days)

Open the script and change the flags in its **SETTINGS** block. Everything in that block is already set to the values used for the paper.

**Bayesian optimization (`full_validation.py`)**

- `RUN_SEARCH = True` and a **new** `CSV_PREFIX` starts a new search. With the paper settings this takes several days. Progress is saved every `SAVE_EVERY` evaluations.
- `WARM_START = True` continues the run saved under `CSV_PREFIX`.

**Shape-composition sweep (`full_megasims.py`)**

1. `RUN_PILOT = True` times one microrobot so you can estimate the total run time on your computer.
2. `RUN_SWEEP = True` runs the sweep. Each shape is saved after every composition point; use `SHAPES_TO_RUN = ['k']` (for example) to run one shape at a time. Rerunning a shape overwrites its file.
3. `RUN_ANALYSIS = True` measures every fold and writes the `analyzed_shape_sweep_*` files.

Long runs use Python's `multiprocessing`. In your own `.py` scripts, call the simulation functions from inside an `if __name__ == '__main__':` block (required on macOS and Windows). The last section of the notebook gives copy-and-paste templates.

---

## How the code relates to the paper

| Paper | Code |
|---|---|
| Acceptance-rejection Monte Carlo algorithm, simulation stages (Figure 3A, B; Supplementary Notes 13–17) | Notebook Sections 2–4; `mod_multihinge_magrun_forward`, `mod_multihinge_runrun_parallel` |
| Junction overlap distribution (Supplementary Note 12) | `vary_overlap`, `vary_specific_overlap` |
| Clustering of final structures (Supplementary Notes 18, 19) | Notebook Section 5; `_cluster_by_hinge_count` |
| Bayesian optimization and validation against experiments (Figure 3C, D; Supplementary Note 20; Table S3) | Notebook Section 6; `full_validation.py`; `optimize_experimental_match`, `optimal_parameters` |
| Area-weighted radius of gyration (Supplementary Note 21) | Notebook Section 8; `analyze_dataset` |
| Subunit composition and compaction (Figure 4A) | Notebook Sections 7–8; `full_megasims.py` |
| Pair energies with the strip-charge model (Figure 2F; Supplementary Notes 9, 11) | Notebook Section 9; `pair_energy_table`, `plot_pair_stability_heatmap` |

Units throughout are micrometers, degrees and joules, unless a function states k_BT (1 k_BT = 4.11 × 10⁻²¹ J at 298 K).

---

## Citation

If you use this code, please cite the paper above [and the archived version of this repository: DOI to be added].

## License

[To be added — e.g. MIT]

## Contact

Collin C. Kemper · C. Wyatt Shields IV (Charles.Shields@colorado.edu), University of Colorado Boulder
