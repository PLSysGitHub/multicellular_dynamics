"""Energy-distance model selection for the models listed in a manifest (see README)."""

import os
# single-threaded linear algebra, so that results are reproducible
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from energy_distance import (complexity_front, energy_scores, load_source,
                             paired_comparison, prepare_clouds)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(manifest_path, output, max_distance=200.0, tail=0.05,
        zero_variance="error", trust_pickle=False):
    manifest_path, output = Path(manifest_path).resolve(), Path(output)
    manifest = json.loads(manifest_path.read_text())
    if not 0 < tail < 0.5:
        raise ValueError("tail must be between 0 and 0.5")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new/empty output directory; existing results will not be overwritten")
    output.mkdir(parents=True, exist_ok=True)
    all_scores, all_front, all_comparisons, all_selected, all_draws = [], [], [], [], []
    audit = {"manifest": manifest, "max_distance_um": max_distance, "tail": tail,
             "zero_variance": zero_variance, "distance_estimator": "unrooted empirical V-statistic",
             "paired_delta_de_definition": "2 * (ES_candidate - ES_best)",
             "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
             "cohorts": {}}
    seen_cells = set()
    for cohort in manifest["cohorts"]:
        cell = cohort["cell_type"]
        if cell in seen_cells:
            raise ValueError("Use one explicit preprocessing cohort per cell type per run")
        seen_cells.add(cell)
        exp = load_source(cohort["experiment"], manifest_path.parent, trust_pickle)
        specs = cohort["models"]
        if exp.provenance["role"] != "experiment" or not specs:
            raise ValueError("Need an experimental source and at least one model")
        models = [load_source(spec["statistics"], manifest_path.parent, trust_pickle) for spec in specs]
        if any(m.provenance["role"] != "simulation" for m in models):
            raise ValueError("Model inputs must have simulation role")
        if exp.provenance["preprocessing"]["cell_type"] != cell:
            raise ValueError("Cohort cell_type does not match experimental provenance")
        if len({spec["identifier"] for spec in specs}) != len(specs):
            raise ValueError("Duplicate model identifier")
        counts = {len(m.values) for m in models}
        ensembles = {m.provenance["simulation_ensemble"] for m in models}
        if len(counts) != 1 or len(ensembles) != 1:
            raise ValueError("All models of a cell type need the same number of realizations and the same simulation_ensemble")
        x, ys, weights, cohort_audit = prepare_clouds(exp, models, max_distance, zero_variance)
        rows, per_model_scores = [], {}
        for spec, model, y in zip(specs, models, ys):
            nb = spec["n_basis_functions"]
            if isinstance(nb, bool) or not isinstance(nb, int) or nb < 0:
                raise ValueError("n_basis_functions must be a nonnegative integer (retained interaction terms)")
            scores, de = energy_scores(x, y, weights)
            row = {"cell_type": cell, "identifier": spec["identifier"],
                   "n_basis_functions": nb, "energy_distance": de,
                   "mean_energy_score": float(scores.mean()), "n_experimental": len(x),
                   "n_simulated": len(y), "simulation_ensemble": model.provenance["simulation_ensemble"]}
            rows.append(row)
            per_model_scores[spec["identifier"]] = scores
        front = complexity_front(rows)
        best = min(rows, key=lambda r: (r["energy_distance"], r["n_basis_functions"], r["identifier"]))
        comparisons = []
        for candidate in front:
            summary, delta = paired_comparison(per_model_scores[candidate["identifier"]],
                                               per_model_scores[best["identifier"]], tail)
            comparisons.append({"cell_type": cell, "identifier": candidate["identifier"],
                                "n_basis_functions": candidate["n_basis_functions"],
                                "best_identifier": best["identifier"], **summary})
            all_draws.extend({"cell_type": cell, "identifier": candidate["identifier"],
                              "experimental_replicate_id": rid, "paired_delta_de": float(value)}
                             for rid, value in zip(exp.replicate_ids, delta))
        accepted = {r["identifier"] for r in comparisons if r["accepted"]}
        selected = min((r for r in front if r["identifier"] in accepted),
                       key=lambda r: (r["n_basis_functions"], r["energy_distance"], r["identifier"]))
        selected_index = next(i for i, spec in enumerate(specs) if spec["identifier"] == selected["identifier"])
        for row, y in zip(rows, ys):
            _, similarity = energy_scores(ys[selected_index], y, weights)
            row["distance_to_selected"] = similarity
            row["is_front"] = row["identifier"] in {r["identifier"] for r in front}
            row["is_best"] = row["identifier"] == best["identifier"]
            row["is_selected"] = row["identifier"] == selected["identifier"]
        all_selected.append({"cell_type": cell, "selected_identifier": selected["identifier"],
                             "selected_n_basis_functions": selected["n_basis_functions"],
                             "selected_energy_distance": selected["energy_distance"],
                             "best_identifier": best["identifier"], "best_energy_distance": best["energy_distance"]})
        cohort_audit["experimental_provenance"] = exp.provenance
        cohort_audit["simulation_provenance"] = {s["identifier"]: m.provenance for s, m in zip(specs, models)}
        cohort_audit["npz_sha256"] = {s["path"]: hashlib.sha256((manifest_path.parent / s["path"]).read_bytes()).hexdigest()
                                      for s in [cohort["experiment"]] + [s["statistics"] for s in specs] if "path" in s}
        audit["cohorts"][cell] = cohort_audit
        all_scores.extend(rows)
        all_front.extend(front)
        all_comparisons.extend(comparisons)
        print(f"{cell}: {len(rows)} models; front {len(front)}; selected {selected['identifier']} (Nb={selected['n_basis_functions']})", flush=True)
    if not all_scores:
        raise ValueError("Manifest has no cohorts/models")
    for name, rows in (("scores", all_scores), ("complexity_front", all_front),
                       ("paired_comparisons", all_comparisons), ("selected_models", all_selected),
                       ("paired_draws", all_draws)):
        write_csv(output / f"{name}.csv", rows)
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    return all_selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-distance", type=float, default=200,
                        help="largest radial bin centre (um) of the correlation functions; 200 in the paper")
    parser.add_argument("--tail", type=float, default=0.05)
    parser.add_argument("--zero-variance", choices=("error", "drop"), default="error")
    parser.add_argument("--trust-pickle", action="store_true")
    args = parser.parse_args()
    run(args.manifest, args.output, args.max_distance, args.tail, args.zero_variance, args.trust_pickle)


if __name__ == "__main__":
    main()
