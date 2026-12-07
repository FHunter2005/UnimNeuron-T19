"""
Pilot check 1 (PROTOCOL.md section 12): logging parity.

Runs the same stream through two or three copies of the Safe model in lockstep:

    plain      the unmodified baseline model, no logger (logger "off")
    observed   the same model with the RuleObserver attached (logger "on")
    diagnosed  observed + the diagnostic recorders (H3), if present

After every prediction and after every learning step it compares, with exact equality:
the prediction, every rule's centre / sigma / support / w / class_counts, the model's
global statistics (global_mean, global_X2, K), current_feature_weights, the separability
buffer and the random-generator state. It also checks that the runner's own loop
(run_protocol.prequential) gives the same predictions, and that ENF_UnimNeuron_Safe.py is
byte-identical (line endings aside) to the version tagged baseline-original.

Usage (from the project root, inside the venv):

    python t19/common/parity.py                       # pilot: Agrawal seed 0, FULL, budget 5
    python t19/common/parity.py --variant NO_W
    python t19/common/parity.py --budget 20           # budgets where merges can happen
    python t19/common/parity.py --limit 3000          # quick check, written to smoke/

Writes results_protocol/<pilot|smoke>/parity/<stream>_<run key>.json and exits with
status 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T19 = os.path.dirname(HERE)
ROOT = os.path.dirname(T19)
if __package__ in (None, ""):
    sys.path.insert(0, ROOT)

from t19.common import run_protocol as rp  # noqa: E402
from t19.common.rule_logger import RuleObserver  # noqa: E402

RULE_FIELDS = ("center", "sigma", "support", "w", "class_counts")


# -------------------------------------------------------------- state snapshot

def snapshot(model) -> Dict[str, Any]:
    """Everything that can influence the model's future predictions or learning."""
    buf = model.sep_buffer
    return dict(
        n_rules=len(model.rules),
        rules=[{f: getattr(r, f) for f in RULE_FIELDS} for r in model.rules],
        global_mean=model.global_mean,
        global_X2=model.global_X2,
        K=model.K,
        current_feature_weights=model.current_feature_weights,
        sep_buffer_X=np.asarray(buf.X, dtype=float),   # one array instead of 200 small ones
        sep_buffer_y=np.asarray(buf.y, dtype=int),
        rng_state=model.rng.bit_generator.state,
    )


def _equal(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def first_difference(ref: Dict[str, Any], other: Dict[str, Any]) -> Optional[str]:
    """Name of the first field that differs, or None if the snapshots are identical."""
    if ref["n_rules"] != other["n_rules"]:
        return f"n_rules ({ref['n_rules']} vs {other['n_rules']})"
    for i, (ra, rb) in enumerate(zip(ref["rules"], other["rules"])):
        for f in RULE_FIELDS:
            if not _equal(ra[f], rb[f]):
                return f"rules[{i}].{f}"
    for k in ("global_mean", "global_X2", "K", "current_feature_weights",
              "sep_buffer_X", "sep_buffer_y", "rng_state"):
        if not _equal(ref[k], other[k]):
            return k
    return None


# ----------------------------------------------------------------- the check

def lockstep(cfg: Dict[str, Any], X: np.ndarray, y: np.ndarray, *, variant: str, budget: Optional[int],
             recorder_factories: Sequence = (), extra_hooks: Sequence = ()) -> Dict[str, Any]:
    """Drive the copies side by side exactly as run_protocol.prequential does.

    extra_hooks are attached to the observed copies only (used by the tests to prove a
    state change is caught).
    """
    warmup = int(cfg["preprocessing"]["warmup"])
    block_size = int(cfg["evaluation"]["block_size"])
    no_w = bool(cfg["model"]["variants"][variant]["no_w"])

    copies: List[Dict[str, Any]] = []
    plain = rp.make_model(cfg, X.shape[1], budget)
    copies.append(dict(name="plain", model=plain, obs=None, hooks=[]))
    observed = rp.make_model(cfg, X.shape[1], budget)
    copies.append(dict(name="observed", model=observed, obs=RuleObserver(observed, warmup=warmup),
                       hooks=list(extra_hooks)))
    if recorder_factories:
        diag = rp.make_model(cfg, X.shape[1], budget)
        obs = RuleObserver(diag, warmup=warmup)
        hooks = list(extra_hooks)
        for make in recorder_factories:
            _, h = make(diag, obs, warmup)
            hooks.append(h)
        copies.append(dict(name="diagnosed", model=diag, obs=obs, hooks=hooks))

    failure: Optional[Dict[str, Any]] = None
    predictions: List[int] = []
    n_compared = 0

    def compare(t: int, stage: str) -> bool:
        nonlocal failure, n_compared
        ref = snapshot(copies[0]["model"])
        for c in copies[1:]:
            diff = first_difference(ref, snapshot(c["model"]))
            if diff:
                failure = dict(t=t, stage=stage, copy=c["name"], field=diff)
                return False
        n_compared += 1
        return True

    if not compare(-1, "initial"):
        return dict(ok=False, failure=failure, n_state_comparisons=n_compared, predictions=predictions)

    for t in range(len(y)):
        x_t = X[t:t + 1]
        yt = int(y[t])
        if t >= warmup:
            preds = [int(c["model"].predict(x_t)[0]) for c in copies]
            if len(set(preds)) > 1:
                failure = dict(t=t, stage="predict", field="prediction",
                               values={c["name"]: p for c, p in zip(copies, preds)})
                break
            predictions.append(preds[0])
            for c in copies:
                for h in c["hooks"]:
                    h(t, x_t, yt, preds[0], c["model"], c["obs"])
            if not compare(t, "after hooks"):
                break
        for c in copies:
            if c["obs"]:
                c["obs"].begin_step(t)
            c["model"].partial_fit(x_t, np.array([yt]))
            if no_w:
                rp.enforce_no_w(c["model"])
            if c["obs"]:
                c["obs"].end_step()          # also runs pilot check 2 (accounting)
                if rp.is_checkpoint(t, warmup, block_size):
                    c["obs"].checkpoint(t)   # snapshots must not change the model either
        if not compare(t, "after learning"):
            break

    return dict(ok=failure is None, failure=failure, n_state_comparisons=n_compared,
                n_steps=len(y), predictions=predictions,
                n_events_logged=len(copies[1]["obs"].events))


def baseline_source_unchanged(tag: str = "baseline-original") -> Dict[str, Any]:
    """ENF_UnimNeuron_Safe.py equals the tagged baseline version, ignoring CR/LF differences."""
    path = os.path.join(ROOT, "ENF_UnimNeuron_Safe.py")
    try:
        out = subprocess.run(["git", "show", f"{tag}:ENF_UnimNeuron_Safe.py"], cwd=ROOT,
                             capture_output=True, timeout=10)
        if out.returncode != 0:
            return dict(ok=None, note=f"could not read {tag} from git")
        with open(path, "rb") as f:
            same = out.stdout.replace(b"\r", b"") == f.read().replace(b"\r", b"")
        return dict(ok=same, tag=tag)
    except Exception as e:  # git missing etc.
        return dict(ok=None, note=str(e))


def run_parity(cfg: Dict[str, Any], cfg_hash: str, *, stream: str, seed: Optional[int], variant: str,
               budget: Optional[int], limit: Optional[int] = None, with_diagnostics: bool = True,
               stream_builder=rp.build_stream, extra_hooks: Sequence = ()) -> Dict[str, Any]:
    warmup = int(cfg["preprocessing"]["warmup"])
    X_raw, y, _, _ = stream_builder(stream, seed, cfg, limit)
    X, _ = rp.WarmupMinMax(X_raw[:warmup], float(cfg["preprocessing"]["zero_range_replacement"])).transform(X_raw)

    factories = []
    if with_diagnostics:
        h3 = rp.h3_recorder_factory(cfg)
        if h3:
            factories.append(h3)

    start = time.perf_counter()
    ls = lockstep(cfg, X, y, variant=variant, budget=budget, recorder_factories=factories,
                  extra_hooks=extra_hooks)

    # The runner's own loop must give the same predictions as the lockstep copies.
    runner_match = None
    if ls["ok"]:
        m = rp.make_model(cfg, X.shape[1], budget)
        res = rp.prequential(m, RuleObserver(m, warmup=warmup), X, y, warmup=warmup,
                             recent=int(cfg["evaluation"]["recent_window"]),
                             no_w=bool(cfg["model"]["variants"][variant]["no_w"]))
        runner_match = [r["y_hat"] for r in res["rows"]] == ls["predictions"]

    source = baseline_source_unchanged()
    checks = dict(
        lockstep_identical=ls["ok"],
        runner_loop_matches=runner_match,
        baseline_source_unchanged=source["ok"],
    )
    return dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        config_sha256=cfg_hash, git_commit=rp._git("rev-parse", "HEAD"),
        run=dict(stream=stream, seed=seed, variant=variant, budget=budget, limit=limit),
        copies=["plain", "observed"] + (["diagnosed"] if factories else []),
        passed=all(v is True for v in checks.values()),
        checks=checks,
        failure=ls["failure"],
        n_steps=ls.get("n_steps"), n_state_comparisons=ls["n_state_comparisons"],
        n_predictions_compared=len(ls["predictions"]), n_events_logged=ls.get("n_events_logged"),
        baseline_source=source,
        compared_fields=[f"rule.{f}" for f in RULE_FIELDS] + [
            "n_rules", "global_mean", "global_X2", "K", "current_feature_weights",
            "sep_buffer_X", "sep_buffer_y", "rng_state", "prediction"],
        elapsed_s=time.perf_counter() - start,
    )


def main(argv=None) -> int:
    cfg, cfg_hash = rp.load_config()
    ag = cfg["streams"]["agrawal"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", choices=["agrawal", "elec2"], default="agrawal")
    ap.add_argument("--seed", type=int, default=int(ag["pilot_seed"]))
    ap.add_argument("--variant", choices=list(cfg["model"]["variants"]), default="FULL")
    ap.add_argument("--budget", type=lambda s: None if s in ("none", "inf") else int(s),
                    default=int(cfg["model"]["max_rules_reference"]), help="rule budget, or 'inf'")
    ap.add_argument("--limit", type=int, help="first N observations only (written to smoke/)")
    ap.add_argument("--no-diagnostics", action="store_true", help="skip the diagnosed (H3) copy")
    args = ap.parse_args(argv)

    seed = None if args.stream == "elec2" else args.seed
    rep = run_parity(cfg, cfg_hash, stream=args.stream, seed=seed, variant=args.variant,
                     budget=args.budget, limit=args.limit, with_diagnostics=not args.no_diagnostics)

    outdir = os.path.join(ROOT, cfg["outputs"]["results_dir"], "smoke" if args.limit else "pilot", "parity")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{args.stream}_{rp.run_key(args.variant, args.budget, seed)}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)

    print(f"parity {'PASSED' if rep['passed'] else 'FAILED'}: {rep['n_steps']} steps, "
          f"{rep['n_state_comparisons']} state comparisons, copies={rep['copies']}, "
          f"{rep['elapsed_s']:.1f}s -> {os.path.relpath(path, ROOT)}")
    for k, v in rep["checks"].items():
        print(f"  {k}: {v}")
    if rep["failure"]:
        print(f"  first failure: {rep['failure']}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
