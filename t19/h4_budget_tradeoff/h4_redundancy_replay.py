"""Measure block redundancy by replaying the published, full-length T19 runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import platform
from statistics import mean

import numpy as np
import river

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from t19.h4_budget_tradeoff.h4_analysis import FIELDS, budget_label, sha256, write_csv
from t19.h2_redundancy.h2_redundancy import select_pairs
from t19.common.run_protocol import (CONFIG_PATH, ROOT, RuleObserver, WarmupMinMax, build_stream,
                          load_config, make_model, plan, prequential, run_key)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class BlockRedundancy:
    """Use raw activations from prediction and class distributions at block end."""

    def __init__(self, model, observer, config):
        self.model = model
        self.observer = observer
        self.pair_config = config["h2"]
        self.block_size = config["evaluation"]["block_size"]
        self.warmup = config["preprocessing"]["warmup"]
        if self.pair_config["pair_window_blocks"] != 1:
            raise ValueError("H4 reuses the H2 definition over one discovery block")
        self.history = []
        self.blocks = []
        self.activations = None
        self.compute = model._compute_rule_activations_and_dists

    def capture(self, x):
        activations, distances = self.compute(x)
        self.activations = activations
        return activations, distances

    def record(self, t, x, y_true, y_pred, model, observer):
        if len(self.history) == self.block_size:
            self.close_block()
        ids = observer.ids_in_order()
        acts = self.activations
        if acts is None or len(ids) != len(acts):
            raise RuntimeError(f"Prediction activations do not match live rule IDs at {t}")
        total = float(acts.sum())
        self.history.append({rid: (float(a), float(a / total) if total > 0 else None)
                             for rid, a in zip(ids, acts)})
        self.activations = None

    def close_block(self):
        if len(self.history) != self.block_size:
            return  # A partial final block is excluded by the frozen protocol.
        ids = self.observer.ids_in_order()
        probs = {rid: rule.class_probs() for rid, rule in zip(ids, self.model.rules)}
        pairs, _ = select_pairs(self.history, ids, probs, self.pair_config, match_controls=False)
        assessable = sum(pair["status"] == "eligible" for pair in pairs)
        redundant = sum(pair["redundant"] for pair in pairs)
        share = redundant / assessable if assessable else None
        if len(ids) < 2:
            share = 0.0  # Zero by the explicit H4 rule when fewer than two rules exist.
        self.blocks.append(dict(
            block=len(self.blocks), t_start=self.warmup + len(self.blocks) * self.block_size,
            n_observations=self.block_size, n_rules_at_selection=len(ids), n_pairs=len(pairs),
            n_assessable_pairs=assessable, n_redundant_pairs=redundant, redundant_pair_share=share,
        ))
        self.history.clear()


def replay(run, config_path, reference, source_hashes):
    config, config_hash = load_config(config_path)
    key = run_key(run["variant"], run["budget"], run["seed"])
    folder = reference / run["stream"] / key
    manifest = read_json(folder / "manifest.json")
    summary = read_json(folder / "summary.json")
    expected_churn = read_json(folder / "churn_summary.json")
    if (manifest["run"] != dict(run, limit=None) or not manifest["is_protocol_run"]
            or manifest["config_sha256"] != config_hash):
        raise ValueError(f"Reference run does not match the supplied protocol: {folder}")
    versions = {"numpy": np.__version__, "river": river.__version__}
    if any(v != manifest["packages"][p] for p, v in versions.items()):
        raise ValueError(f"Install the published run's NumPy and River versions: {manifest['packages']}")

    warmup = config["preprocessing"]["warmup"]
    block_size = config["evaluation"]["block_size"]
    X_raw, y, names, meta = build_stream(run["stream"], run["seed"], config)
    if names != manifest["feature_names"] or len(y) != summary["n_observations"]:
        raise ValueError(f"Replay stream does not match the reference: {folder}")
    if meta.get("label_check") != summary.get("label_check"):
        raise ValueError(f"Agrawal label check differs from the reference: {folder}")
    scaler = WarmupMinMax(X_raw[:warmup], config["preprocessing"]["zero_range_replacement"])
    X, _ = scaler.transform(X_raw)
    model = make_model(config, X.shape[1], run["budget"])
    observer = RuleObserver(model, warmup=warmup)
    recorder = BlockRedundancy(model, observer, config)
    # The next pre-learning hook consumes the activations used by model.predict().
    model._compute_rule_activations_and_dists = recorder.capture
    result = prequential(model, observer, X, y, warmup=warmup,
                         recent=config["evaluation"]["recent_window"],
                         no_w=config["model"]["variants"][run["variant"]]["no_w"],
                         hooks=(recorder.record,))
    recorder.close_block()

    last = result["rows"][-1]
    if (result["cm_cum"].tolist() != summary["confusion_cum"]
            or last["f1_cum"] != summary["final"]["f1_cum"]
            or last["n_rules"] != summary["final"]["n_rules"]
            or len(result["rows"]) != summary["n_scored"]
            or observer.churn_summary(block_size) != expected_churn):
        raise ValueError(f"Replay predictions or block churn differ from the published run: {folder}")
    if len(recorder.blocks) != summary["n_scored"] // block_size:
        raise ValueError(f"Unexpected number of complete blocks: {folder}")
    shares = [b["redundant_pair_share"] for b in recorder.blocks if b["redundant_pair_share"] is not None]
    row = dict(
        data_kind="experimental", protocol_sha256=config_hash, stream=run["stream"],
        seed=run["seed"], variant=run["variant"], max_rules=budget_label(run["budget"]),
        n_scored=summary["n_scored"], macro_f1=last["f1_cum"], retained_rules_final=last["n_rules"],
        mean_redundant_pair_share=mean(shares) if shares else None,
        n_complete_blocks=len(recorder.blocks), n_redundancy_blocks=len(shares),
        churn_per_1000=expected_churn["churn_per_1000"],
    )
    provenance = dict(run=run, published_commit=manifest["git_commit"], versions=versions,
                      python=platform.python_version(),
                      stream_sha256=hashlib.sha256(X_raw.tobytes() + y.tobytes()).hexdigest(),
                      reference_sha256={n: sha256(folder / n) for n in
                                        ("manifest.json", "summary.json", "churn_summary.json")},
                      source_sha256=source_hashes)
    return dict(summary=row, blocks=recorder.blocks, provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--config", type=Path, default=Path(CONFIG_PATH))
    parser.add_argument("--reference", type=Path, default=Path(ROOT) / "t19/results_protocol/main")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config, _ = load_config(args.config)
    runs = plan("main", config) + plan("sweep", config)
    paths = ("ENF_UnimNeuron_Safe.py", "t19/h4_budget_tradeoff/h4_redundancy_replay.py", "t19/common/run_protocol.py",
             "t19/common/rule_logger.py", "t19/h2_redundancy/h2_redundancy.py")
    hashes = {p: sha256(Path(ROOT) / p) for p in paths}
    args.output.mkdir(parents=True, exist_ok=False)
    partial = args.output / "runs"
    partial.mkdir()
    results = {}
    # Long unbounded runs start first, so they can run alongside smaller budgets.
    schedule = sorted(enumerate(runs), key=lambda item: -(item[1]["budget"] or float("inf")))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(replay, r, args.config, args.reference, hashes): i for i, r in schedule}
        for job in as_completed(jobs):
            index = jobs[job]
            result = results[index] = job.result()
            r = result["summary"]
            key = run_key(r["variant"], runs[index]["budget"], runs[index]["seed"])
            (partial / f"{r['stream']}_{key}.json").write_text(json.dumps(result, allow_nan=False) + "\n",
                                                              encoding="utf-8")
            print(f"[{len(results)}/{len(runs)}] {r['stream']} {key}: "
                  f"{r['n_redundancy_blocks']}/{r['n_complete_blocks']} measured blocks", flush=True)
    ordered = [results[i] for i in range(len(runs))]
    write_csv(args.output / "run_summaries.csv", [r["summary"] for r in ordered], FIELDS)
    key_fields = ("stream", "seed", "variant", "max_rules")
    write_csv(args.output / "redundancy_blocks.csv", [
        {**{field: r["summary"][field] for field in key_fields}, **block}
        for r in ordered for block in r["blocks"]
    ])
    (args.output / "replay_provenance.json").write_text(
        json.dumps([r["provenance"] for r in ordered], indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
