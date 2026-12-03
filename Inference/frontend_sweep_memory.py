"""Grid search of the multicellular memory parameters (tau, beta) (SI Sec. "Determining memory parameters").

For each (tau, beta) on the grid, the paper pipeline (``frontend_sweep_average.py``) infers and simulates
one interaction model with these memory parameters. The velocity autocorrelation of the simulations is
compared with the experiment through R^2 on a logarithmic scale (``evaluate_statistics.py``), and the
grid point with the highest R^2 (averaged over density bins) is reported.

Usage (outputs go to WORK_DIR, by default the repository root):

    python frontend_sweep_memory.py --cell-type MDA-MB-231 --force-type "g(vij,vi)_poly" --n-exp 3
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import dill as pickle
import numpy as np


def grid_value(x):
    return str(float(round(x, 3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell-type", required=True, choices=["MCF10A", "HT1080", "MDA-MB-231"])
    parser.add_argument("--force-type", default="g(dx,dv)_poly")
    parser.add_argument("--order", default="1")
    parser.add_argument("--n-exp", default="2")
    parser.add_argument("--taus", default="0.2,0.4,0.6,0.8,1.0,1.2,1.4", help="memory times tau (h)")
    parser.add_argument("--betas", default="0,0.5,1,1.5,2,2.5,3,3.5,4", help="memory strengths beta (h^-2)")
    parser.add_argument("--base-path", default=os.environ.get("WORK_DIR", str(Path(__file__).resolve().parents[1])),
                        help="working directory of the frontends (WORK_DIR)")
    args = parser.parse_args()

    run_id = f"memory_sweep_{args.cell_type}"
    sweep = Path(__file__).resolve().parent / "frontend_sweep_average.py"
    taus = [grid_value(float(t)) for t in args.taus.split(",")]
    betas = [grid_value(float(b)) for b in args.betas.split(",")]

    for beta in betas:
        for tau in taus:
            env = {**os.environ, "WORK_DIR": str(Path(args.base_path).resolve()), "INFERENCE_ID": run_id, "CELL_TYPES": args.cell_type,
                   "FORCE_TYPES": args.force_type, "ORDERS": args.order, "N_EXPS": args.n_exp,
                   "MEMORY_TAU": tau, "MEMORY_BETA": beta}
            print(f"tau={tau} h, beta={beta} h^-2", flush=True)
            subprocess.run([sys.executable, str(sweep)], env=env, check=True)

    evaluation_dir = Path(args.base_path).resolve() / "inference_results" / run_id / "evaluation_results"
    r2 = np.full((len(betas), len(taus)), np.nan)
    for i, beta in enumerate(betas):
        for j, tau in enumerate(taus):
            pattern = (f"evaluation_weighted_cell_type={args.cell_type}_force_type={args.force_type}_"
                       f"order={args.order}_N_exp={args.n_exp}_*_tau_{tau}_beta_{beta}_*.pickle")
            files = glob.glob(str(evaluation_dir / glob.escape(pattern).replace(r"[*]", "*")))
            if len(files) == 1:
                with open(files[0], "rb") as f:
                    r2[i, j] = np.nanmean(pickle.load(f)["Sim"]["Autocorrelation"])

    np.savez(evaluation_dir / "memory_grid_R2_autocorrelation.npz", taus=np.array(taus, float),
             betas=np.array(betas, float), R2=r2)
    if np.isfinite(r2).any():
        i, j = np.unravel_index(np.nanargmax(r2), r2.shape)
        print(f"Best match: tau={taus[j]} h, beta={betas[i]} h^-2 (R^2 autocorrelation = {r2[i, j]:.3f})")


if __name__ == "__main__":
    main()
