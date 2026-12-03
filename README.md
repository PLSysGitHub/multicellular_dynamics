# multicellular_dynamics

Code for inference, simulation and model selection of cell–cell interactions in 1D
multicellular migration, accompanying

> B. J. Hoogland, T. Brandstätter, E. Brieger, J. O. Rädler and C. P. Broedersz,
> *Learning the interactions underlying multicellular migration using many-body
> stochastic inference*. (https://arxiv.org/html/2611.10138v1)

Contact: b.j.hoogland@vu.nl

## Contents

| Path | Purpose |
|---|---|
| `Inference/frontend_sweep_average.py` | Main sweep: inference, basis reduction, simulation and behavior statistics for all interaction classes |
| `Inference/frontend_sweep_density.py` | Same, with the model inferred separately in each density bin |
| `Inference/frontend_sweep_average_minimal.py` | Same, for five models that start from hand-chosen basis functions |
| `Inference/frontend_sweep_memory.py` | Grid search of the memory parameters (τ, β) |
| `Inference/check_self_consistency.py` | Re-runs the sweep on data simulated from a selected model |
| `Inference/data_processing.py`, `analysis.py`, `infer_simulate.py` | Data preprocessing, behavior statistics, inference and simulation |
| `Inference/evaluate_statistics.py`, `plot_*.py` | Summary heatmaps and figures |
| `Inference/SIFI_markov_memory_v0.3.1/` | Modified copy of StochasticInertialForceInference (see its README) |
| `experimental_data/` | Cell trajectories of the three cell types |
| `model_selection/` | Energy-distance model selection (see [model_selection/README.md](model_selection/README.md)) |

## Installation

Python ≥ 3.10, on Linux or macOS (the sweeps use the `fork` start method for their worker
processes, which Windows does not have).

```bash
python -m pip install -r requirements.txt
```

## Data

`experimental_data/` contains the tracked cell trajectories, one NumPy file per cell type,
`experimental_data/lanes_<cell type>/Data_full.npy` (cell types `MCF10A`, `MDA-MB-231`,
`HT1080`), with shape `[movie, frame, cell, coordinate]`: nucleus positions in µm along
the track, one frame every 10 min, and NaN or 0 where a cell is not present.

## Running

The sweeps read the data from `WORK_DIR/experimental_data/` and write results to
`WORK_DIR/inference_results/` and `WORK_DIR/log/`. `WORK_DIR` is the repository root by
default, so the sweeps run on the bundled data without further setup.

From the repository root:

```bash
python Inference/frontend_sweep_average.py
```

Each step uses 128 worker processes (one per bootstrap realization), so the full sweep
is meant for a compute node. A subset of the sweep is selected with environment
variables:

| Variable | Default | Format |
|---|---|---|
| `WORK_DIR` | repository root | path |
| `INFERENCE_ID` | `sweep_average` | name of the output folder in `inference_results/` |
| `DATA_ROOT` | `experimental_data` | path, relative to `WORK_DIR` |
| `CELL_TYPES` | `MCF10A,MDA-MB-231,HT1080` | comma-separated |
| `FORCE_TYPES` | all nine interaction classes | **semicolon**-separated, e.g. `g(dx,dv)_poly;g(dx,vij,vi)_poly` |
| `ORDERS` | `1,3` | comma-separated polynomial orders |
| `N_EXPS` | `1,2,3,4,5` | comma-separated numbers of exponential kernels |
| `MEMORY_PARAMS` | `0` | `0`: memory parameters from multicellular data, `1`: from isolated cells |

For example, a single model:

```bash
CELL_TYPES=HT1080 FORCE_TYPES="g(dx,dv)_poly" ORDERS=1 N_EXPS=2 python Inference/frontend_sweep_average.py
```

Results are written to `WORK_DIR/inference_results/<INFERENCE_ID>/`. The
per-realization statistics in `experimental_statistics/` and
`predicted_statistics/bootstrapping/` are the input of the model selection.

## Citation

See [CITATION.cff](CITATION.cff).

## Licence

MIT, see [LICENSE](LICENSE). `Inference/SIFI_markov_memory_v0.3.1/` is third-party
code and keeps its authors' terms.
