"""Experimental cloud: behavior statistics of seeded whole-movie bootstraps.

Uses ``Inference/data_processing.py`` and ``Inference/analysis.py`` with the settings of
``Inference/frontend_sweep_average.py``.
"""

import os
# single-threaded linear algebra, so that results are reproducible
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from energy_distance import Cloud, save_cloud, vector_from_sweep_statistics


def density_label(n_cells, d_n):
    return "cells_" + "_".join(str(int(n)) for n in range(int(n_cells - d_n), int(n_cells + d_n) + 1))


def make_movie_draws(movie_ids, n_movies, n_replicates, seed):
    """Draw whole movies with replacement; the same draw is used for all statistics and densities."""
    movie_ids = np.asarray(movie_ids)
    if len(movie_ids) < 2 or n_replicates < 2:
        raise ValueError("Need >=2 nonempty movies and >=2 bootstrap realizations")
    return np.random.default_rng(seed).choice(movie_ids, size=(n_replicates, n_movies), replace=True)


def run(config_path, output, n_replicates=128, seed=2026):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Inference"))
    from analysis import StatisticCalculator
    from data_processing import Multicellular_data

    config_path, output = Path(config_path).resolve(), Path(output)
    cfg = json.loads(config_path.read_text())
    if output.exists():
        raise FileExistsError(output)
    raw_path = config_path.parent / cfg["movies"]
    raw = np.array(np.load(raw_path, allow_pickle=False), dtype=float, copy=True)
    if raw.ndim != 4:
        raise ValueError("Movies must have shape [movie, frame, cell, coordinate]")

    n_cells_stats = np.asarray(cfg["N_cells_stats"], dtype=float)
    d_n_stats = cfg["d_N_stats"]
    # memory parameters (tau=1, beta=0) are not used for the statistics
    data = Multicellular_data(raw, cfg["dt_hours"], 1, 0, cfg.get("factor_divide", 500), True,
                              cfg["N_cell_inf"], cfg["d_N_inf"])
    *_, v0 = data.convert_data_to_ULI(cfg["percentile"])

    nonempty = [i for i in range(data.N_part) if np.isfinite(data.Data_array[i]).any()]
    draws = make_movie_draws(nonempty, data.N_part, n_replicates, seed)
    labels = [density_label(n, d_n_stats) for n in n_cells_stats]
    bins = {k: np.asarray(cfg[k], dtype=float) for k in ("bins_r", "bins_v", "bins_v2")}

    vectors, names = [], None
    for i, draw in enumerate(draws):
        data.Data_array_bootstrapped = data.Data_array[draw]
        data.Velocity_array_bootstrapped = data.Velocity_array[draw]
        calc = StatisticCalculator(data, False, True, n_replicates, n_cells_stats, d_n_stats)
        stats = calc.run_statistic_calculation(bins["bins_r"], bins["bins_v"], bins["bins_v2"], v0,
                                               cfg["thresh_distance"], cfg["n_cluster_thresh"], cfg["dT"],
                                               cfg["thresh_flocking"], cfg["thresh_vel"])
        vector, these_names = vector_from_sweep_statistics(list(stats), labels)
        if names is not None and names != these_names:
            raise ValueError("Feature definition changed across bootstraps")
        names = these_names
        vectors.append(vector)
        print(f"Experimental bootstrap {i + 1}/{n_replicates}", flush=True)

    preprocessing = {"cell_type": cfg["cell_type"], "percentile": cfg["percentile"], "v0": float(v0),
                     "dt_hours": cfg["dt_hours"], "density_bins": labels,
                     "statistic_definition": cfg["statistic_definition"]}
    inference_dir = Path(__file__).resolve().parents[1] / "Inference"
    provenance = {"role": "experiment", "explicit_realizations": True, "joint_across_features": True,
                  "resampling_unit": "movie", "seed": seed, "preprocessing": preprocessing,
                  "generator_config": cfg, "movie_draws": draws.tolist(),
                  "movies_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                  "estimator_sha256": {name: hashlib.sha256((inference_dir / name).read_bytes()).hexdigest()
                                       for name in ("analysis.py", "data_processing.py")}}
    save_cloud(output, Cloud(np.array(vectors), names, [str(i) for i in range(n_replicates)], provenance))
    print(f"Saved {n_replicates} movie-bootstrap vectors (v0 = {v0:.4g} um/h): {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run(args.config, args.output, args.replicates, args.seed)
