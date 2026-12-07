"""
T19 protocol runner: runs the Safe UnimNeuron model as t19/PROTOCOL.md describes,
with the rule logger attached. Baseline files are imported, never edited.

Usage (from the project root, inside the project venv):

    python t19/common/run_protocol.py --phase pilot              # Agrawal seed 0, FULL, budget 5
    python t19/common/run_protocol.py --phase main               # FULL + NO_W, 5 Agrawal seeds + Elec2 (12 runs)
    python t19/common/run_protocol.py --phase sweep              # FULL budgets 3, 10, 20, unbounded (24 runs; budget 5 reused from main)
    python t19/common/run_protocol.py --phase pilot --limit 1000 # quick smoke test, written to smoke/, never mixed with real runs

Options: --streams agrawal elec2, --seeds 7 17, --output-dir NEW_ROOT,
--no-h2, --overwrite (re-run finished runs).

Each run writes to t19/results_protocol/<phase dir>/<stream>/<variant>_b<budget>_s<seed>/:
    metrics.csv          one row per scored step: label, prediction, cumulative and recent accuracy / Macro-F1, rule count
    events.csv, steps.csv, churn_summary.json   from the rule logger
    summary.json         final metrics, timing, clipping, label check
    manifest.json        versions, git commit, config hash, seeds, settings
    h2_comparisons.csv   matched H2 exclusion comparisons; summary.json also includes H2 diagnostics
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T19 = os.path.dirname(HERE)
ROOT = os.path.dirname(T19)
if __package__ in (None, ""):
    sys.path.insert(0, ROOT)

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe  # noqa: E402  (baseline, unchanged)
from t19.common.rule_logger import RuleObserver  # noqa: E402
from t19.h2_redundancy.h2_redundancy import H2Recorder  # noqa: E402
from t19.h1_hidden_activity import h1_survival as survival  # noqa: E402

CONFIG_PATH = os.path.join(T19, "protocol_config.json")


# ---------------------------------------------------------------------- config

def load_config(path: str = CONFIG_PATH) -> Tuple[Dict[str, Any], str]:
    with open(path, "rb") as f:
        raw = f.read()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


# --------------------------------------------------------------------- streams

def _to_numpy(pairs, n: int) -> Tuple[np.ndarray, np.ndarray, List[str], List[dict]]:
    """First n (x, y) pairs -> X, y in {0, 1}. Feature order = keys of the first x (as the baseline)."""
    X, y, xs, names = [], [], [], None
    for i, (x, label) in enumerate(pairs):
        if i >= n:
            break
        if names is None:
            names = list(x.keys())
        X.append([float(x[k]) for k in names])
        y.append(int(bool(label)))   # False/True or 0/1 -> 0/1 (PROTOCOL.md section 3)
        xs.append(x)
    if len(y) < n:
        raise RuntimeError(f"stream ended after {len(y)} of {n} observations")
    return np.asarray(X, float), np.asarray(y, int), names, xs


def build_stream(name: str, seed: Optional[int], cfg: Dict[str, Any], n: Optional[int] = None):
    """Return X (raw), y, feature names and stream metadata for one run."""
    from river import datasets
    from river.datasets import synth

    s = cfg["streams"][name]
    n = int(n or s["n_observations"])
    if name == "elec2":
        X, y, names, _ = _to_numpy(iter(datasets.Elec2()), n)   # original order, no shuffling
        return X, y, names, dict(stream="elec2", n=n, seed=None)

    if name == "agrawal":
        drift_seed = seed + int(s["drift_stream_seed_offset"])
        f_before, f_after = int(s["classification_function_before"]), int(s["classification_function_after"])
        common = dict(balance_classes=bool(s["balance_classes"]), perturbation=float(s["perturbation"]))
        before = synth.Agrawal(classification_function=f_before, seed=seed, **common)
        after = synth.Agrawal(classification_function=f_after, seed=drift_seed, **common)
        # The mixing seed decides, per observation, which generator it comes from.
        # The protocol does not name one; we use the run seed and record it in the manifest.
        stream = synth.ConceptDriftStream(stream=before, drift_stream=after, seed=seed,
                                          position=int(s["position"]), width=int(s["width"]))
        X, y, names, xs = _to_numpy(iter(stream), n)
        meta = dict(stream="agrawal", n=n, seed=seed, drift_stream_seed=drift_seed, mixing_seed=seed,
                    function_before=f_before, function_after=f_after,
                    position=int(s["position"]), width=int(s["width"]), **common)
        meta["label_check"] = agrawal_label_check(xs, y, before, after, s["phases"], mixing_seed=seed,
                                                  position=int(s["position"]), width=int(s["width"]))
        return X, y, names, meta

    raise ValueError(f"unknown stream {name!r}")


def replay_drift_source(n: int, mixing_seed: int, position: int, width: int) -> np.ndarray:
    """Which generator produced each observation (True = drift stream).

    Replays river's ConceptDriftStream.__iter__ (0.27): one rng.random() per observation,
    drift stream taken unless the draw exceeds the sigmoid probability. The label check
    below fails if this replay ever disagrees with river.
    """
    import math
    import random
    rng = random.Random(mixing_seed)
    out = np.zeros(n, bool)
    for i in range(n):
        p = 1.0 / (1.0 + math.exp(-4.0 * float(i + 1 - position) / float(width)))
        out[i] = not (rng.random() > p)
    return out


def agrawal_label_check(xs: Sequence[dict], y: np.ndarray, before, after, phases, *,
                        mixing_seed: int, position: int, width: int) -> Dict[str, Any]:
    """Pilot check 4: every label equals the classification function of the generator that produced it.

    river blends the two concepts with a sigmoid, so a few "pre" observations already come
    from the new function and a few "post" ones from the old. Comparing each label with its
    own source's function is exact (expected 1.0). Also reported: how mixed each phase is,
    and how often the two functions disagree, so a 1.0 match is meaningful.
    """
    f0 = before._classification_functions[before.classification_function]
    f1 = after._classification_functions[after.classification_function]
    a = np.array([f0(**x) for x in xs], int)
    b = np.array([f1(**x) for x in xs], int)
    src = replay_drift_source(len(y), mixing_seed, position, width)
    expected = np.where(src, b, a)
    pre, post = int(phases["pre_end_exclusive"]), int(phases["post_start_inclusive"])

    def share(arr, sl=slice(None)):
        seg = arr[sl]
        return float(seg.mean()) if seg.size else None

    return dict(
        label_matches_source_fn=share(expected == y),          # must be 1.0
        n_mismatches=int((expected != y).sum()),
        share_from_new_concept=dict(pre=share(src, slice(0, pre)), transition=share(src, slice(pre, post)),
                                    post=share(src, slice(post, None))),
        functions_disagree_share=share(a != b),
    )


# ---------------------------------------------------------------- preprocessing

class WarmupMinMax:
    """Min-max scaling fitted on the warm-up rows only (PROTOCOL.md section 3)."""

    def __init__(self, X_warmup: np.ndarray, zero_range_replacement: float = 1.0):
        self.lo = X_warmup.min(axis=0)
        rng = X_warmup.max(axis=0) - self.lo
        self.zero_range = rng == 0
        self.range = np.where(self.zero_range, float(zero_range_replacement), rng)

    def transform(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z = (X - self.lo) / self.range
        clipped = (Z < 0.0) | (Z > 1.0)
        return np.clip(Z, 0.0, 1.0), clipped


# --------------------------------------------------------------------- metrics

def macro_f1(cm: np.ndarray) -> float:
    """Mean of per-class F1 for a 2x2 confusion matrix cm[true, pred]; F1 = 0 when undefined."""
    f1s = []
    for c in (0, 1):
        tp = cm[c, c]
        fp = cm[1 - c, c]
        fn = cm[c, 1 - c]
        d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f1s))


def enforce_no_w(model) -> None:
    """Same as exp_ablation.enforce_no_w (copied: importing that module builds all its datasets)."""
    for r in model.rules:
        r.w = np.ones_like(r.w, dtype=float)


# ------------------------------------------------------------------ one run

StepHook = Callable[[int, np.ndarray, int, int, Any, RuleObserver], None]


def is_checkpoint(t: int, warmup: int, every: Optional[int]) -> bool:
    """End of the warm-up, then the end of every full block of `every` scored observations."""
    if not every:
        return False
    return t == warmup - 1 or (t >= warmup and (t - warmup + 1) % every == 0)


def prequential(model, obs: RuleObserver, X: np.ndarray, y: np.ndarray, *, warmup: int, recent: int,
                no_w: bool, hooks: Sequence[StepHook] = (),
                checkpoint_every: Optional[int] = None) -> Dict[str, Any]:
    """Warm-up (learn only), then predict-then-learn. Returns per-step metrics and timing.

    hooks are called on every scored step after the prediction and before learning, with
    (t, x_row, y_true, y_pred, model, obs). obs.ids_in_order() aligns rules with IDs (H2/H3).
    """
    cm_cum = np.zeros((2, 2), int)
    cm_recent = np.zeros((2, 2), int)
    window: deque = deque()
    rows = []
    t_predict = t_learn = t_hooks = 0.0
    wrappers_start, steps_start = obs.overhead_wrappers_s, obs.overhead_steps_s

    for t in range(len(y)):
        x_t = X[t:t + 1]
        yt = int(y[t])
        if t >= warmup:
            s = time.perf_counter()
            y_hat = int(model.predict(x_t)[0])
            t_predict += time.perf_counter() - s
            s = time.perf_counter()
            for h in hooks:
                h(t, x_t, yt, y_hat, model, obs)
            t_hooks += time.perf_counter() - s
            cm_cum[yt, y_hat] += 1
            cm_recent[yt, y_hat] += 1
            window.append((yt, y_hat))
            if len(window) > recent:
                a, b = window.popleft()
                cm_recent[a, b] -= 1

        obs.begin_step(t)
        s = time.perf_counter()
        model.partial_fit(x_t, np.array([yt]))
        if no_w:
            enforce_no_w(model)
        t_learn += time.perf_counter() - s
        obs.end_step()
        if is_checkpoint(t, warmup, checkpoint_every):
            obs.checkpoint(t)

        if t >= warmup:
            n_cum, n_rec = cm_cum.sum(), cm_recent.sum()
            rows.append(dict(t=t, y=yt, y_hat=y_hat, correct=int(yt == y_hat),
                             acc_cum=np.trace(cm_cum) / n_cum, f1_cum=macro_f1(cm_cum),
                             acc_recent=np.trace(cm_recent) / n_rec, f1_recent=macro_f1(cm_recent),
                             n_rules=len(model.rules)))

    # The wrappers run inside partial_fit; begin/end_step run outside it.
    return dict(rows=rows, t_predict=t_predict, t_learn_incl_wrappers=t_learn, t_hooks=t_hooks,
                observer_wrappers_s=obs.overhead_wrappers_s - wrappers_start,
                observer_steps_s=obs.overhead_steps_s - steps_start, cm_cum=cm_cum)


def make_model(cfg: Dict[str, Any], n_features: int, budget: Optional[int]):
    m = cfg["model"]
    return EvolvingNeuroFuzzyUnimSafe(
        n_features=n_features, n_classes=2, max_rules=budget,
        **m["hyperparameters"],
        **{k: v for k, v in m["inert_baseline_kwargs"].items() if not k.startswith("_")},
    )


def run_key(variant: str, budget: Optional[int], seed: Optional[int]) -> str:
    return f"{variant}_b{'inf' if budget is None else budget}_s{'none' if seed is None else seed}"


def h3_recorder_factory(cfg: Dict[str, Any]):
    """Attach the team's H3Recorder (t19/h3_purity_reliability/h3_recorder.py) if it is present."""
    try:
        from t19.h3_purity_reliability.h3_recorder import H3Recorder
    except ImportError:
        return None

    def make(model, obs: RuleObserver, warmup: int):
        rec = H3Recorder(model, obs.ids_in_order, warmup=warmup,
                         strong_min=float(cfg["h3"]["strong_activation_min_normalized"]))
        return rec, rec
    return make


def run_one(cfg: Dict[str, Any], cfg_hash: str, *, stream: str, seed: Optional[int], variant: str,
            budget: Optional[int], outdir: str, limit: Optional[int] = None,
            hooks: Sequence[StepHook] = (), recorder_factories: Sequence = (),
            h2_enabled: bool = True,
            stream_builder=build_stream) -> Dict[str, Any]:
    """One run. recorder_factories: callables (model, obs, warmup) -> (recorder, hook);
    each recorder's write(outdir) is called at the end. H2 is attached by default
    and finalized separately, since H2Recorder uses finish() rather than write()."""
    pre = cfg["preprocessing"]
    ev = cfg["evaluation"]
    warmup = int(pre["warmup"])

    X_raw, y, names, meta = stream_builder(stream, seed, cfg, limit)
    scaler = WarmupMinMax(X_raw[:warmup], float(pre["zero_range_replacement"]))
    X, clipped = scaler.transform(X_raw)

    model = make_model(cfg, X.shape[1], budget)
    obs = RuleObserver(model, warmup=warmup)
    recorders, all_hooks = [], list(hooks)
    for make in recorder_factories:
        rec, hook = make(model, obs, warmup)
        recorders.append(rec)
        all_hooks.append(hook)

    h2_recorder = (H2Recorder(model, obs.ids_in_order, cfg, outdir=outdir)
                   if h2_enabled else None)
    if h2_recorder is not None:
        # prequential supplies a (1, n_features) row; H2 requires a flat vector.
        all_hooks.append(lambda t, x, yt, y_hat, m, o: h2_recorder.record(t, x[0], yt))

    wall = time.perf_counter()
    h2_summary = None
    h2_finalize_s = 0.0
    try:
        res = prequential(model, obs, X, y, warmup=warmup, recent=int(ev["recent_window"]),
                          no_w=bool(cfg["model"]["variants"][variant]["no_w"]), hooks=all_hooks,
                          checkpoint_every=int(ev["block_size"]))
    finally:
        if h2_recorder is not None:
            started = time.perf_counter()
            h2_summary = h2_recorder.finish()
            h2_finalize_s = time.perf_counter() - started
    wall = time.perf_counter() - wall

    os.makedirs(outdir, exist_ok=True)
    for rec in recorders:
        rec.write(outdir)
    with open(os.path.join(outdir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0]))
        w.writeheader()
        w.writerows(res["rows"])
    obs.write(outdir, block_size=int(ev["block_size"]))

    last = res["rows"][-1]
    clip_post = clipped[warmup:]
    summary = dict(
        stream=stream, seed=seed, variant=variant, budget=budget,
        n_observations=int(len(y)), n_scored=len(res["rows"]),
        final=dict(acc_cum=last["acc_cum"], f1_cum=last["f1_cum"],
                   acc_recent=last["acc_recent"], f1_recent=last["f1_recent"], n_rules=last["n_rules"]),
        confusion_cum=res["cm_cum"].tolist(),
        timing_s=dict(model_predict=res["t_predict"],
                      model_learn=res["t_learn_incl_wrappers"] - res["observer_wrappers_s"],
                      observer=res["observer_wrappers_s"] + res["observer_steps_s"],
                      diagnostics=res["t_hooks"] + h2_finalize_s, wall=wall),
        diagnostics=[type(r).__name__ for r in recorders]
                    + (["H2Recorder"] if h2_recorder is not None else []),
        h2=h2_summary,
        clipping=dict(share_values_clipped=float(clip_post.mean()) if clip_post.size else 0.0,
                      share_by_feature=dict(zip(names, map(float, clip_post.mean(axis=0)))),
                      zero_range_features=[n for n, z in zip(names, scaler.zero_range) if z]),
        label_check=meta.get("label_check"),
        survival=survival.run_survival_summary(obs.events, obs.steps, warmup, int(ev["block_size"])),
    )
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        protocol_version=cfg.get("protocol_version"), config_sha256=cfg_hash,
        git_commit=_git("rev-parse", "HEAD"), git_tags_at_head=_git("tag", "--points-at", "HEAD"),
        python=platform.python_version(), platform=platform.platform(),
        packages=_versions(["numpy", "river", "scipy"]),
        run=dict(stream=stream, seed=seed, variant=variant, budget=budget, limit=limit),
        stream_meta={k: v for k, v in meta.items() if k != "label_check"},
        feature_names=names, warmup=warmup, block_size=int(ev["block_size"]),
        recent_window=int(ev["recent_window"]),
        is_protocol_run=limit is None,
        h2_enabled=h2_enabled,
    )
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return summary


def _git(*args) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except Exception:
        return None


def _versions(pkgs) -> Dict[str, Optional[str]]:
    from importlib import metadata
    out = {}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


# ------------------------------------------------------------------- run plans

def plan(phase: str, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The runs of PROTOCOL.md section 11. Elec2 has no seed (one run)."""
    ag = cfg["streams"]["agrawal"]
    streams = [("agrawal", s) for s in ag["main_seeds"]] + [("elec2", None)]
    ref = int(cfg["model"]["max_rules_reference"])
    if phase == "pilot":
        return [dict(stream="agrawal", seed=int(ag["pilot_seed"]), variant="FULL", budget=ref)]
    if phase == "main":
        return [dict(stream=st, seed=sd, variant=v, budget=ref)
                for v in ("FULL", "NO_W") for st, sd in streams]
    if phase == "sweep":
        return [dict(stream=st, seed=sd, variant="FULL", budget=b)
                for b in cfg["h4"]["budgets"] if b != ref for st, sd in streams]
    raise ValueError(phase)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["pilot", "main", "sweep"], required=True)
    ap.add_argument("--streams", nargs="*", choices=["agrawal", "elec2"])
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--limit", type=int, help="first N observations only (smoke test; written to smoke/)")
    ap.add_argument("--output-dir", help="Separate results root. The runner adds pilot/, main/ or smoke/.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-h3", action="store_true", help="do not attach the H3 recorder")
    ap.add_argument("--no-h2", action="store_true", help="do not attach H2 (enabled by default)")
    args = ap.parse_args(argv)

    cfg, cfg_hash = load_config()
    factories = []
    h3 = None if args.no_h3 else h3_recorder_factory(cfg)
    if h3:
        factories.append(h3)
    elif not args.no_h3:
        print("note: t19/h3_purity_reliability/h3_recorder.py not found, running without the H3 recorder")
    base = args.output_dir or os.path.join(ROOT, cfg["outputs"]["results_dir"])
    # Sweep runs sit next to the main runs, so the budget-5 runs are reused, not duplicated.
    phase_dir = "smoke" if args.limit else ("pilot" if args.phase == "pilot" else "main")

    runs = plan(args.phase, cfg)
    if args.streams:
        runs = [r for r in runs if r["stream"] in args.streams]
    if args.seeds:
        runs = [r for r in runs if r["seed"] is None or r["seed"] in args.seeds]

    for i, r in enumerate(runs, 1):
        outdir = os.path.join(base, phase_dir, r["stream"], run_key(r["variant"], r["budget"], r["seed"]))
        tag = f"[{i}/{len(runs)}] {r['stream']} {run_key(r['variant'], r['budget'], r['seed'])}"
        if os.path.exists(os.path.join(outdir, "manifest.json")) and not args.overwrite:
            print(f"{tag}: already done, skipping (use --overwrite to re-run)")
            continue
        s = run_one(cfg, cfg_hash, outdir=outdir, limit=args.limit, recorder_factories=factories,
                    h2_enabled=not args.no_h2, **r)
        with open(os.path.join(outdir, "churn_summary.json"), encoding="utf-8") as f:
            churn = json.load(f)
        print(f"{tag}: acc={s['final']['acc_cum']:.3f} f1={s['final']['f1_cum']:.3f} "
              f"rules={s['final']['n_rules']} churn/1000={churn['churn_per_1000']:.1f} "
              f"time={s['timing_s']['wall']:.1f}s -> {outdir}")


if __name__ == "__main__":
    main()
