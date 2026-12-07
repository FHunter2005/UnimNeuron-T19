"""Standalone H2 runner using the preserved Safe model and RuleObserver.

From the project root:
    python t19/h2_redundancy/h2_run.py --mode pilot
    python t19/h2_redundancy/h2_run.py --mode main
    python t19/h2_redundancy/h2_run.py --mode main --stream agrawal
    python t19/h2_redundancy/h2_run.py --mode pilot --detailed
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import importlib.metadata
from itertools import islice
import json
from pathlib import Path
import pickle
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from t19.common.rule_logger import RuleObserver
from t19.h2_redundancy.h2_redundancy import H2Recorder, binary_metrics
from t19.h2_redundancy.h2_analysis import analyze_runs


def load_stream(name, seed, config, n=None):
    from river import datasets
    if name == "agrawal":
        from river.datasets import synth
        c = config["streams"]["agrawal"]
        common = dict(balance_classes=c["balance_classes"], perturbation=c["perturbation"])
        ds = synth.ConceptDriftStream(
            stream=synth.Agrawal(classification_function=c["classification_function_before"], seed=seed, **common),
            drift_stream=synth.Agrawal(classification_function=c["classification_function_after"],
                                     seed=seed + c["drift_stream_seed_offset"], **common),
            position=c["position"], width=c["width"], seed=seed)
    else:
        if config["streams"]["elec2"]["shuffle"]:
            raise ValueError("Elec2 must retain its original order")
        ds = datasets.Elec2()
    n = config["streams"][name]["n_observations"] if n is None else n
    rows = list(islice(iter(ds), n))
    if len(rows) != n:
        raise ValueError(f"Expected {n} observations, received {len(rows)}")
    names = list(rows[0][0])
    X = np.array([[x[k] for k in names] for x, _ in rows], dtype=float)
    y = np.array([int(y) for _, y in rows], dtype=int)
    if not np.isfinite(X).all() or not set(y) <= {0, 1}:
        raise ValueError("Streams must have finite numeric features and binary labels")
    return X, y, names


def fit_warmup_scaler(X, config):
    c = config["preprocessing"]
    warmup = int(c["warmup"])
    if not 0 < warmup < len(X) or c["scaling"] != "minmax_fit_on_warmup_only":
        raise ValueError("Need a nonempty warm-up and scored period with warm-up-only minmax scaling")
    low = X[:warmup].min(axis=0)
    span = X[:warmup].max(axis=0) - low
    span[span == 0] = c["zero_range_replacement"]
    if np.any(span <= 0):
        raise ValueError("Scaler spans must be positive")
    scaled = (X - low) / span
    outside = (scaled < 0) | (scaled > 1)
    info = dict(minimum=low.tolist(), scale_range=span.tolist(), fit_observations=warmup,
                scored_feature_value_clip_fraction=float(outside[warmup:].mean()),
                scored_observation_clip_fraction=float(outside[warmup:].any(axis=1).mean()),
                clipping_enabled=bool(c["clip_to_unit_interval"]))
    if c["clip_to_unit_interval"]:
        scaled = np.clip(scaled, 0, 1)
    return scaled, info


def model_kwargs(config, d):
    c = config["model"]
    return dict(n_features=d, n_classes=2, max_rules=c["max_rules_reference"],
                **c["hyperparameters"], **{k: v for k, v in c["inert_baseline_kwargs"].items() if not k.startswith("_")})


def enforce_variant(model, variant, config):
    if config["model"]["variants"][variant]["no_w"]:
        for r in model.rules:
            r.w[:] = 1.0


def state_bytes(model):
    # Exclude observer-injected bound methods; include every numerical/buffer/RNG field.
    return pickle.dumps({k: v for k, v in vars(model).items()
                         if k not in ("_create_rule", "_maybe_merge_last_rule")})


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    files = [ROOT / "ENF_UnimNeuron_Safe.py", Path(__file__),
             Path(__file__).with_name("h2_redundancy.py"), Path(__file__).with_name("h2_analysis.py"),
             ROOT / "t19" / "common" / "rule_logger.py"]
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, digest


def run_one(X_raw, y, feature_names, *, config, mode, variant, stream, seed, outdir,
            reduced=False, config_path=None, detailed=False):
    outdir = Path(outdir)
    # Never silently mix or overwrite previous research outputs.
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {outdir}. Choose a new --output-dir.")
    outdir.mkdir(parents=True, exist_ok=True)
    X, scaling = fit_warmup_scaler(X_raw, config)
    warmup = config["preprocessing"]["warmup"]
    model = EvolvingNeuroFuzzyUnimSafe(**model_kwargs(config, X.shape[1]))
    observer = RuleObserver(model, warmup=warmup)
    recorder = H2Recorder(model, observer.ids_in_order, config, outdir=outdir, detailed=detailed)
    reference = EvolvingNeuroFuzzyUnimSafe(**model_kwargs(config, X.shape[1])) if mode == "pilot" else None
    versions = {}
    for p in ["numpy", "river", "scipy", "pandas"]:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    hashes, digest = code_hashes()
    config_digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    input_digest = hashlib.sha256(X_raw.tobytes() + y.tobytes()).hexdigest()
    manifest = dict(mode=mode, reduced=reduced, stream=stream, variant=variant, seed=seed,
                    n_observations=len(y), feature_names=feature_names, git_commit=commit,
                    code_files_sha256=hashes, code_sha256=digest, config_sha256=config_digest,
                    stream_sha256=input_digest, python=platform.python_version(), package_versions=versions,
                    configuration=config, scaling=scaling,
                    timing_note="Model predict/update excludes observer/diagnostics; pilot parity checks timed separately.")
    if detailed:
        (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        (outdir / "effective_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pred, truth = [], []
    model_seconds = observer_seconds = parity_seconds = 0.0
    checkpoint_rows = []
    passed = True
    try:
        predictions_file = ((outdir / "predictions.csv").open("w", newline="", encoding="utf-8")
                            if detailed else nullcontext(None))
        with predictions_file as f:
            writer = csv.DictWriter(f, fieldnames=["t", "y", "prediction", "n_rules_before_learning"]) if f else None
            if writer:
                writer.writeheader()
            for t, (x, target) in enumerate(zip(X, y)):
                if t >= warmup:
                    started = perf_counter()
                    prediction = int(model.predict(x[None, :])[0])
                    model_seconds += perf_counter() - started
                    if reference is not None:
                        started = perf_counter()
                        before = state_bytes(model)
                        expected = int(reference.predict(x[None, :])[0])
                        assert prediction == expected, f"Pilot prediction parity failed at {t}"
                        parity_seconds += perf_counter() - started
                    started = perf_counter()
                    recorder.record(t, x, int(target))
                    observer_seconds += perf_counter() - started
                    if reference is not None:
                        started = perf_counter()
                        assert before == state_bytes(model), f"Diagnostic changed state at {t}"
                        parity_seconds += perf_counter() - started
                    pred.append(prediction)
                    truth.append(int(target))
                    if writer:
                        writer.writerow(dict(t=t, y=int(target), prediction=prediction, n_rules_before_learning=len(model.rules)))
                started = perf_counter()
                observer.begin_step(t)
                observer_seconds += perf_counter() - started
                started = perf_counter()
                model.partial_fit(x[None, :], np.array([target]))
                enforce_variant(model, variant, config)
                model_seconds += perf_counter() - started
                started = perf_counter()
                observer.end_step()
                observer_seconds += perf_counter() - started
                if reference is not None:
                    started = perf_counter()
                    reference.partial_fit(x[None, :], np.array([target]))
                    enforce_variant(reference, variant, config)
                    assert state_bytes(reference) == state_bytes(model), f"Learning state parity failed at {t}"
                    parity_seconds += perf_counter() - started
                if detailed and t >= warmup and (t - warmup + 1) % config["evaluation"]["block_size"] == 0:
                    recent = config["evaluation"]["recent_window"]
                    checkpoint_rows.append(dict(t=t, n_scored=len(truth), n_rules=len(model.rules),
                                                **binary_metrics(truth, pred),
                                                **{"recent_" + k: v for k, v in binary_metrics(truth[-recent:], pred[-recent:]).items()}))
                if (t + 1) % 5000 == 0:
                    print(f"  {stream} {variant} seed={seed}: {t+1}/{len(y)}", flush=True)
    except Exception:
        passed = False
        raise
    finally:
        started = perf_counter()
        h2 = recorder.finish()
        observer_seconds += perf_counter() - started
        if not passed:
            (outdir / "FAILED.txt").write_text("Run failed; incomplete CSVs must not be used as research evidence.\n")
    if detailed:
        observer.write(str(outdir), block_size=config["evaluation"]["block_size"])
    if checkpoint_rows:
        with (outdir / "checkpoints.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(checkpoint_rows[0]))
            w.writeheader()
            w.writerows(checkpoint_rows)
    summary = dict(mode=mode, reduced=reduced, stream=stream, variant=variant, seed=seed,
                   budget=config["model"]["max_rules_reference"], n_observations=len(y),
                   config_sha256=config_digest, code_sha256=digest,
                   predictive=binary_metrics(truth, pred), h2=h2,
                   model_seconds=model_seconds, observer_diagnostic_seconds=observer_seconds,
                   pilot_parity_seconds=parity_seconds, pilot_parity_passed=True if reference is not None else None)
    summary["reproducibility"] = manifest
    summary["output_mode"] = "detailed" if detailed else "compact"
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f'  DONE: Macro-F1={summary["predictive"]["macro_f1"]:.4f}; '
          f'H2={h2["status"]}; comparisons={h2["n_eligible_comparisons"]}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "main"], default="pilot")
    parser.add_argument("--stream", choices=["agrawal", "elec2", "both"])
    parser.add_argument("--variant", choices=["FULL", "NO_W", "both"])
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "protocol_config.json"))
    parser.add_argument("--output-dir", help="New results root; existing run directories are never overwritten")
    parser.add_argument("--n-observations", type=int, help="Reduced pilot only; excluded from seed tests")
    parser.add_argument("--detailed", action="store_true", help="Also save per-observation diagnostics and logger files")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.n_observations is not None and args.mode != "pilot":
        parser.error("--n-observations is for a diagnostic pilot only")
    if config["h2"]["test"]["alternative"] != "less":
        parser.error("H2 seed analysis implements the specified one-sided less alternative")
    streams = (["agrawal"] if args.mode == "pilot" else ["agrawal", "elec2"]) if args.stream is None else (
        ["agrawal", "elec2"] if args.stream == "both" else [args.stream])
    variants = ([config["model"]["reference_variant"]] if args.mode == "pilot" else list(config["model"]["variants"])) if args.variant is None else (
        list(config["model"]["variants"]) if args.variant == "both" else [args.variant])
    output = Path(args.output_dir) if args.output_dir else Path(__file__).with_name("output") / args.mode
    for stream in streams:
        seeds = ([config["streams"]["agrawal"]["pilot_seed"]] if args.mode == "pilot" else config["streams"]["agrawal"]["main_seeds"]) if stream == "agrawal" else [None]
        for seed in seeds:
            print(f"Loading {stream}, seed={seed}", flush=True)
            X, y, names = load_stream(stream, seed, config, args.n_observations)
            reduced = len(y) != config["streams"][stream]["n_observations"]
            for variant in variants:
                folder = output / f"{stream}_{variant}_seed_{seed if seed is not None else 'original'}"
                run_one(X, y, names, config=config, mode=args.mode, variant=variant,
                        stream=stream, seed=seed, outdir=folder, reduced=reduced, config_path=args.config,
                        detailed=args.detailed)
    analyze_runs(output, config, detailed=args.detailed)
    print(f"Results: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
