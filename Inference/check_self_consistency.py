r"""Self-consistency check of the full inference pipeline (SI Sec. "Self-consistency", Fig. S14).

A selected model is used as ground truth: its simulated movies (one per experimental movie, same
duration, same cell division) are written as a synthetic ``Data_full.npy``. The full paper sweep
(``frontend_sweep_average.py``: all interaction classes, N_exp, orders, basis reduction, simulation)
is then rerun on these synthetic data. The resulting statistic realizations are scored with the
energy-distance model selection in ``model_selection/`` exactly as for the experiments.

Usage (outputs go to WORK_DIR, by default the repository root):

    python check_self_consistency.py --cell-type MCF10A \
        --identifier "cell_type=MCF10A_force_type=g(dx,dv)_poly_order=1_N_exp=2_percentile_99_tau_0.5_beta_2.5_N_cell_6"

The identifier is that of the ground-truth model in ``inference_results/<source-id>/``.
The ground-truth movies are the simulation of the model inferred on bootstrap realization 0
(``predicted_trajectories/Trajectories_inferred_<identifier>.pickle``).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import dill as pickle
import numpy as np


def write_synthetic_dataset(trajectory_file, output_root, cell_type):
    """Save simulated trajectories in the experimental Data_full format (0 marks a missing cell)."""
    with open(trajectory_file, "rb") as f:
        trajectories = np.array(pickle.load(f), dtype=float)  # [movie, frame, cell, coordinate]
    if trajectories.ndim != 4:
        raise ValueError(f"Expected [movie, frame, cell, coordinate] trajectories, got {trajectories.shape}")
    trajectories[~np.isfinite(trajectories)] = 0.0
    target = Path(output_root) / f"lanes_{cell_type}" / "Data_full.npy"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, trajectories)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell-type", required=True, choices=["MCF10A", "HT1080", "MDA-MB-231"])
    parser.add_argument("--identifier", required=True, help="identifier of the ground-truth (selected) model")
    parser.add_argument("--source-id", default="sweep_average",
                        help="inference_ID of the sweep that contains the ground-truth model")
    parser.add_argument("--base-path", default=os.environ.get("WORK_DIR", str(Path(__file__).resolve().parents[1])),
                        help="working directory of the frontends (WORK_DIR)")
    parser.add_argument("--orders", default="1,3")
    parser.add_argument("--n-exps", default="1,2,3,4,5")
    args = parser.parse_args()

    base = Path(args.base_path).resolve()
    source = base / "inference_results" / args.source_id
    trajectory_file = source / "predicted_trajectories" / f"Trajectories_inferred_{args.identifier}.pickle"
    run_id = f"self_consistency_{args.cell_type}"
    data_root = base / "inference_results" / run_id / "synthetic_data"

    target = write_synthetic_dataset(trajectory_file, data_root, args.cell_type)
    print(f"Synthetic dataset written to {target}")

    env = {**os.environ, "WORK_DIR": str(Path(args.base_path).resolve()), "INFERENCE_ID": run_id, "DATA_ROOT": str(data_root), "CELL_TYPES": args.cell_type,
           "ORDERS": args.orders, "N_EXPS": args.n_exps}
    sweep = Path(__file__).resolve().parent / "frontend_sweep_average.py"
    subprocess.run([sys.executable, str(sweep)], env=env, check=True)

    print("Done. Per-realization statistics are in "
          f"inference_results/{run_id}/experimental_statistics (synthetic 'experiment') and "
          f"inference_results/{run_id}/predicted_statistics/bootstrapping (re-inferred models). "
          "Score them with model_selection/run_selection.py; the ground-truth model's own statistics "
          f"are in inference_results/{args.source_id}/predicted_statistics/bootstrapping.")


if __name__ == "__main__":
    main()
