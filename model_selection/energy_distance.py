"""Energy-distance comparison of experimental and simulated behavior-statistic clouds.

Feature weighting, standardization, energy distance, complexity front and paired comparison.
"""

from dataclasses import dataclass
from pathlib import Path
import glob
import hashlib
import json
import re

import numpy as np
from scipy.spatial.distance import cdist


BLOCK_WEIGHTS = {"velocity": 1.0, "pair": 1.0, "sliding": 1.0,
                 "flock": 0.5, "cluster": 0.5}


@dataclass
class Cloud:
    values: np.ndarray
    names: list[str]
    replicate_ids: list[str]
    provenance: dict


def validate_cloud(cloud):
    cloud.values = np.asarray(cloud.values, dtype=float)
    if cloud.values.ndim != 2 or min(cloud.values.shape) < 1:
        raise ValueError("values must be a nonempty [realization, feature] matrix")
    if len(cloud.names) != cloud.values.shape[1] or len(set(cloud.names)) != len(cloud.names):
        raise ValueError("Feature names must be unique and match the matrix columns")
    if (len(cloud.replicate_ids) != cloud.values.shape[0]
            or len(set(cloud.replicate_ids)) != len(cloud.replicate_ids)):
        raise ValueError("Replicate IDs must be unique and match the matrix rows")
    p = cloud.provenance
    if p.get("explicit_realizations") is not True or p.get("joint_across_features") is not True:
        raise ValueError("Input must contain explicit, jointly calculated realizations, not marginal draws")
    if p.get("role") not in {"experiment", "simulation"}:
        raise ValueError("Provenance role must be experiment or simulation")
    if p["role"] == "experiment" and p.get("resampling_unit") != "movie":
        raise ValueError("Experimental realizations must be movie-level bootstraps")
    if p["role"] == "simulation" and p.get("simulation_ensemble") not in {
        "parameter_bootstrap", "fixed_model_repeats"
    }:
        raise ValueError("Declare simulation_ensemble: parameter_bootstrap or fixed_model_repeats")
    settings = p.get("preprocessing", {})
    for field in ("cell_type", "percentile", "v0", "dt_hours", "density_bins", "statistic_definition"):
        if field not in settings:
            raise ValueError(f"Missing preprocessing metadata: {field}")
    labels = settings["density_bins"]
    if not labels or len(set(labels)) != len(labels) or any("|" in str(x) for x in labels):
        raise ValueError("density_bins must be unique nonempty labels without '|'")
    # Each block must contain every configured density; correlations may have
    # different numbers of radial bins, but not missing density conditions.
    for block in BLOCK_WEIGHTS:
        found = set()
        for name in cloud.names:
            parts = name.split("|")
            if len(parts) < 2 or parts[0] not in BLOCK_WEIGHTS:
                raise ValueError(f"Invalid feature name: {name}")
            if parts[0] == block:
                found.add(parts[1])
        if found != set(map(str, labels)):
            raise ValueError(f"{block}: density labels do not match preprocessing metadata")
    return cloud


def save_cloud(path, cloud):
    validate_cloud(cloud)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, values=cloud.values, feature_names=np.array(cloud.names),
                        replicate_ids=np.array(cloud.replicate_ids),
                        provenance=np.array(json.dumps(cloud.provenance, sort_keys=True)))


def combine_density_clouds(clouds, provenance):
    """Join per-density clouds by realization ID."""
    if not clouds:
        raise ValueError("No density sources")
    ids = clouds[0].replicate_ids
    parts, names = [], []
    labels = []
    for cloud in clouds:
        validate_cloud(cloud)
        if set(cloud.replicate_ids) != set(ids):
            raise ValueError("Density sources must have exactly the same replicate IDs")
        these_labels = cloud.provenance["preprocessing"]["density_bins"]
        labels.extend(these_labels)
        source_settings = {k: v for k, v in cloud.provenance["preprocessing"].items()
                           if k not in {"density_bins", "density_cell_counts"}}
        target_settings = {k: v for k, v in provenance["preprocessing"].items()
                           if k not in {"density_bins", "density_cell_counts"}}
        if source_settings != target_settings or cloud.provenance["role"] != provenance["role"]:
            raise ValueError("Density-source preprocessing/role mismatch")
        index = {rid: i for i, rid in enumerate(cloud.replicate_ids)}
        parts.append(cloud.values[[index[rid] for rid in ids]])
        names.extend(cloud.names)
        if provenance["role"] == "simulation":
            if cloud.provenance["simulation_ensemble"] != provenance["simulation_ensemble"]:
                raise ValueError("Density sources have different simulation ensemble types")
            if provenance["simulation_ensemble"] == "parameter_bootstrap":
                parameter_ids = cloud.provenance.get("parameter_ids")
                target_ids = provenance.get("parameter_ids")
                if (not parameter_ids or target_ids is None or set(parameter_ids) != set(ids)
                        or set(target_ids) != set(ids)
                        or any(parameter_ids[rid] != target_ids[rid] for rid in ids)):
                    raise ValueError("Parameter-bootstrap IDs must agree across all densities")
    if labels != provenance["preprocessing"]["density_bins"]:
        raise ValueError("Density sources must cover configured density order exactly once")
    return validate_cloud(Cloud(np.concatenate(parts, axis=1), names, ids, provenance))


def vector_from_sweep_statistics(payload, density_labels):
    """Feature vector of one realization of the statistics computed by Inference/analysis.py.

    density_labels gives the names of the density bins, in the order of the statistics.
    """
    if not isinstance(payload, (list, tuple)) or len(payload) != 7:
        raise ValueError("Expected the seven-item statistics list of Inference/analysis.py")
    n = len(density_labels)
    values, names = [], []
    for block, index in (("velocity", 1), ("pair", 2)):
        x = np.asarray(payload[index][0], dtype=float)
        y = np.asarray(payload[index][1], dtype=float)
        if y.ndim == 1 and n == 1:
            y = y[None, :]
        if x.ndim != 1 or y.shape != (n, x.size) or not np.all(np.isfinite(x)):
            raise ValueError(f"{block}: radial bins/density shape mismatch")
        for label, row in zip(density_labels, y):
            values.extend(row)
            names.extend(f"{block}|{label}|r={r:.17g}" for r in x)
    sliding = np.asarray(payload[4][0], dtype=float).reshape(-1)
    behavior = np.asarray(payload[5][0], dtype=float)
    if behavior.ndim == 1 and n == 1:
        behavior = behavior[None, :]
    if sliding.shape != (n,) or behavior.ndim != 2 or behavior.shape[0] != n or behavior.shape[1] < 3:
        raise ValueError("Sliding/behavior density shape mismatch")
    for block, y in (("sliding", sliding), ("flock", behavior[:, 0]), ("cluster", behavior[:, 2])):
        values.extend(y)
        names.extend(f"{block}|{label}" for label in density_labels)
    return np.asarray(values, dtype=float), names


def load_source(spec, base_dir, trust_pickle=False):
    """Load a cloud from an NPZ file or from per-realization statistics pickles."""
    base_dir = Path(base_dir)
    if "density_sources" in spec:
        clouds = [load_source(source, base_dir, trust_pickle) for source in spec["density_sources"]]
        provenance = {**spec["provenance"], "density_source_provenance": [c.provenance for c in clouds]}
        cloud = combine_density_clouds(clouds, provenance)
    elif "path" in spec:
        path = base_dir / spec["path"]
        with np.load(path, allow_pickle=False) as data:
            cloud = Cloud(data["values"].copy(), data["feature_names"].tolist(),
                          data["replicate_ids"].tolist(), json.loads(str(data["provenance"].item())))
    elif "pickle_glob" in spec:
        if not trust_pickle:
            raise ValueError("Pickle can execute code. Use --trust-pickle only for your own trusted files")
        import dill
        paths = [Path(p) for p in glob.glob(str(base_dir / spec["pickle_glob"]))]
        if not paths:
            raise FileNotFoundError(spec["pickle_glob"])
        pattern = re.compile(spec.get("replicate_regex", r"_(\d+)\.pickle$"))
        parsed = []
        for path in paths:
            match = pattern.search(path.name)
            if not match:
                raise ValueError(f"Not an individual realization filename: {path}")
            parsed.append((match.group(1), path))
        parsed.sort(key=lambda item: (int(item[0]) if item[0].isdigit() else item[0]))
        provenance = spec["provenance"]
        vectors, names, hashes = [], None, {}
        for replicate_id, path in parsed:
            raw = path.read_bytes()
            vector, new_names = vector_from_sweep_statistics(dill.loads(raw), provenance["preprocessing"]["density_bins"])
            if names is not None and names != new_names:
                raise ValueError(f"Feature bins changed between realizations: {path}")
            names = new_names
            vectors.append(vector)
            hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        cloud = Cloud(np.stack(vectors), names, [x[0] for x in parsed],
                      {**provenance, "source_sha256": hashes})
    else:
        raise ValueError("A source needs path (NPZ) or pickle_glob")
    validate_cloud(cloud)
    expected = spec.get("expected_replicates", 128)
    if len(cloud.values) != expected:
        raise ValueError(f"Expected {expected} realizations, found {len(cloud.values)}")
    return cloud


def feature_weights(names, density_labels):
    """Equal block weight; equal densities inside each block; equal bins within density."""
    weights = np.zeros(len(names))
    for block, total in BLOCK_WEIGHTS.items():
        for label in density_labels:
            mask = np.array([name.startswith(f"{block}|{label}|") or name == f"{block}|{label}"
                             for name in names])
            if not mask.any():
                raise ValueError(f"No features for {block}, density {label}")
            weights[mask] = total / len(density_labels) / mask.sum()
    if np.any(weights <= 0):
        raise ValueError("Unrecognized/unweighted features")
    return weights / weights.sum()


def prepare_clouds(experiment, models, max_distance=200.0, zero_variance="error"):
    """Use one experimental scale and one shared feature mask for all models."""
    validate_cloud(experiment)
    if len(experiment.values) < 2 or not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("Need >=2 experimental realizations and a positive maximum distance")
    names = experiment.names
    orderings = []
    for model in models:
        validate_cloud(model)
        if model.provenance["preprocessing"] != experiment.provenance["preprocessing"]:
            raise ValueError("Experimental/simulation preprocessing metadata differ")
        if set(model.names) != set(names):
            raise ValueError("Experimental and simulated feature bins differ")
        lookup = {name: i for i, name in enumerate(model.names)}
        orderings.append([lookup[name] for name in names])
    in_range = np.ones(len(names), dtype=bool)
    for i, name in enumerate(names):
        if name.split("|")[0] in {"velocity", "pair"}:
            try:
                r = float(name.split("|r=")[1])
            except (ValueError, IndexError):
                raise ValueError(f"Missing radial coordinate: {name}") from None
            in_range[i] = np.isfinite(r) and 0 <= r <= max_distance
    keep = in_range.copy()
    center = experiment.values.mean(axis=0)
    scale = experiment.values.std(axis=0, ddof=1)
    constant = (scale <= 0) & keep
    if constant.any() and zero_variance == "error":
        raise ValueError("Zero experimental bootstrap SD; use --zero-variance drop to explicitly omit these features")
    if zero_variance not in {"error", "drop"}:
        raise ValueError("Unknown zero-variance policy")
    keep &= scale > 0
    retained = [name for name, flag in zip(names, keep) if flag]
    arrays = [experiment.values] + [m.values[:, order] for m, order in zip(models, orderings)]
    if any(not np.all(np.isfinite(a[:, in_range])) for a in arrays):
        raise ValueError("Non-finite statistic values within the distance range; check for empty density or distance bins")
    weights = feature_weights(retained, experiment.provenance["preprocessing"]["density_bins"])
    x = (experiment.values[:, keep] - center[keep]) / scale[keep]
    ys = [(model.values[:, order][:, keep] - center[keep]) / scale[keep]
          for model, order in zip(models, orderings)]
    audit = {"feature_names": retained, "weights": weights.tolist(),
             "experimental_center": center[keep].tolist(), "experimental_sd": scale[keep].tolist(),
             "dropped_constant_features": [name for name, flag in zip(names, constant) if flag],
             "excluded_range_features": [name for name, flag in zip(names, keep | constant) if not flag],
             "n_features": len(retained), "max_distance_um": max_distance}
    return x, ys, weights, audit


def distances(a, b, weights):
    a, b, weights = np.asarray(a), np.asarray(b), np.asarray(weights)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]
            or weights.shape != (a.shape[1],) or len(a) == 0 or len(b) == 0):
        raise ValueError("Distance shape mismatch/empty cloud")
    if not all(np.all(np.isfinite(v)) for v in (a, b, weights)) or np.any(weights <= 0):
        raise ValueError("Distances require finite inputs and positive weights")
    root_weight = np.sqrt(weights / weights.sum())
    return cdist(a * root_weight, b * root_weight, metric="euclidean")


def energy_scores(x, y, weights):
    """Energy score of each row of x against cloud y, and the energy distance (V-statistic) between x and y."""
    cross = distances(x, y, weights)
    within_y = distances(y, y, weights).mean()
    within_x = distances(x, x, weights).mean()
    scores = cross.mean(axis=1) - 0.5 * within_y
    return scores, float(2 * scores.mean() - within_x)


def complexity_front(rows):
    """Retain only strict improvements over every lower-complexity model."""
    best_by_nb = {}
    for row in rows:
        nb = row["n_basis_functions"]
        previous = best_by_nb.get(nb)
        if previous is None or (row["energy_distance"], row["identifier"]) < (previous["energy_distance"], previous["identifier"]):
            best_by_nb[nb] = row
    front, best = [], np.inf
    for nb in sorted(best_by_nb):
        row = best_by_nb[nb]
        if row["energy_distance"] < best:
            front.append(row)
            best = row["energy_distance"]
    return front


def paired_comparison(candidate_scores, best_scores, tail=0.05):
    """Paired singleton-to-cloud energy-distance differences, i.e. 2 delta ES."""
    if not 0 < tail < 0.5:
        raise ValueError("tail must be between 0 and 0.5")
    candidate_scores, best_scores = np.asarray(candidate_scores), np.asarray(best_scores)
    if candidate_scores.shape != best_scores.shape or candidate_scores.ndim != 1:
        raise ValueError("Paired comparisons require the same experimental realizations")
    if candidate_scores.size == 0 or not np.all(np.isfinite(candidate_scores)) or not np.all(np.isfinite(best_scores)):
        raise ValueError("Paired comparisons need nonempty, finite scores")
    delta = 2 * (candidate_scores - best_scores)
    fraction = float(np.mean(delta <= 0))
    return {"median_delta_de": float(np.median(delta)),
            "lower_delta_de": float(np.quantile(delta, tail)),
            "upper_delta_de": float(np.quantile(delta, 1 - tail)),
            "fraction_not_worse": fraction, "accepted": fraction >= tail}, delta


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert per-realization statistics pickles to an NPZ cloud")
    parser.add_argument("source", type=Path, help="JSON source specification (see README)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trust-pickle", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cloud = load_source(json.loads(args.source.read_text()), args.source.resolve().parent, args.trust_pickle)
    save_cloud(args.output, cloud)
