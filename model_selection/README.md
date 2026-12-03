# Energy-distance model selection

Scores inferred models by the energy distance between experimental and simulated
behavior statistics, builds the complexity front, and selects the simplest model
that is not outperformed by the lowest-distance model (see the Methods and
Supplementary Information of the paper).

## Install and test

From the repository root:

```bash
python -m pip install -r model_selection/requirements.txt
python -m unittest discover -s model_selection -p 'test_energy_distance.py'
```

## Method

- Each statistic coordinate is standardized by the experimental bootstrap mean and
  standard deviation.
- Velocity correlation, pair correlation and exchange frequency each have total
  weight 1, and flock and cluster fractions 0.5 each. A block's weight is split
  equally over density bins and then over radial bins.
- Correlation functions use radial bins with centres set by `--max-distance`.
- `D_E` is the energy distance between the experimental cloud (128
  whole-movie bootstraps) and the model cloud (128 simulated datasets, one per
  bootstrap-inferred model).
- Complexity front: the lowest-`D_E` model for each number of basis functions N_b,
  kept only if it beats every simpler model.
- Paired comparison: for each experimental bootstrap realization `b`,
  `ΔD_E(b) = D_E(s_e(b), m) − D_E(s_e(b), m*)`, with `m*` the lowest-`D_E` model. A
  front model is accepted if at least 5% of these are ≤ 0 (`--tail`). The accepted
  model with the fewest basis functions is selected.

## Workflow

1. **Run the inference sweep** (`Inference/frontend_sweep_average.py`, see the
   main README). It saves one statistics file per bootstrap realization:
   - experiment: `inference_results/<ID>/experimental_statistics/Experimental_statistics_cell_type_<cell>_v0_<v0>_N_cells_inf<N>_<i>.pickle`
   - each model: `inference_results/<ID>/predicted_statistics/bootstrapping/Stats_inferred_<identifier>_<i>.pickle`

   The experimental cloud can also be computed on its own:

   ```bash
   python model_selection/bootstrap_experiments.py model_selection/example_movie_bootstrap.json \
       --output experiment_MCF10A.npz [--replicates 128] [--seed 2026]
   ```

   `movies` is the path of `Data_full.npy`, relative to the configuration file. The
   example uses the bundled MCF10A data and settings; the other cell types differ in:

   | Cell type | `percentile` | `N_cell_inf` | `d_N_inf` | `N_cells_stats` |
   |---|---|---|---|---|
   | MCF10A | 99 | 6 | 4 | [3, 5, 7, 9] |
   | MDA-MB-231 | 99 | 5 | 3 | [3, 5, 7] |
   | HT1080 | 95 | 5 | 3 | [4, 6] |

2. **Write a manifest** with, for each cell type, the experiment and all candidate
   models. `example_manifest.json` shows the structure; its file names are
   placeholders. `n_basis_functions` is the number of retained interaction basis
   functions N_b. A statistics source is an NPZ file (`{"path": ...}`) or the
   per-realization pickles of step 1:

   ```json
   {"pickle_glob": "inference_results/<ID>/predicted_statistics/bootstrapping/Stats_inferred_<identifier>_[0-9]*.pickle",
    "provenance": {"role": "simulation", "explicit_realizations": true, "joint_across_features": true,
                   "simulation_ensemble": "parameter_bootstrap",
                   "preprocessing": {"cell_type": "MCF10A", "percentile": 99, "v0": "<v0 in the file names>",
                                     "dt_hours": 0.16666666666666666,
                                     "density_bins": ["cells_2_3_4", "cells_4_5_6", "cells_6_7_8", "cells_8_9_10"],
                                     "statistic_definition": "Inference/analysis.py"}}}
   ```

   For the experiment, use `"role": "experiment"` and `"resampling_unit": "movie"`
   instead of `simulation_ensemble`. The `preprocessing` block must be identical for
   the experiment and all models of a cell type. Paths are relative to the manifest.
   Pickle files can execute code when loaded, so they are only read with
   `--trust-pickle`; use it only for files you produced yourself.

3. **Run the selection and plot the fronts:**

   ```bash
   python model_selection/run_selection.py manifest.json --output results/selection --trust-pickle
   python model_selection/plot_energy_front.py results/selection --output figures/energy_front
   ```

   Outputs: `scores.csv` (all models), `complexity_front.csv`,
   `paired_comparisons.csv`, `paired_draws.csv`, `selected_models.csv` and
   `audit.json` (retained features, weights and input hashes).
