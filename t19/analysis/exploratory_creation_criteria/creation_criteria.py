"""
EXPLORATORY, post-results (not part of the frozen protocol, tag protocol-m6-freeze).

Which branch of the Safe UnimNeuron model triggers each rule creation?
In _update_one the model creates a rule when either
  (R) RANGE: the sample's Chebyshev distance to the global mean lies outside the
      [min, max] range of the rule centres' distances to the global mean
      (R_low: below the minimum, R_high: above the maximum), or
  (F) FAR:   otherwise, the nearest rule (Chebyshev) is at distance >= sigma_g.
The code tests R first (short-circuit), so F is only reached when R is false.
For R creations we also record whether F would have held ("both").

Implementation: one more instance-level wrapper around model._create_rule, placed
on top of the RuleObserver wrapper. At the moment _create_rule is called the model
has already updated global_mean / global_X2 / K and has not touched the rules, so the
wrapper recomputes exactly the quantities _update_one used (same expressions) and
reads them; it never writes model state. Parity with the frozen runs is checked
separately (parity_check in analyse.py).

Usage (from the repo root; numpy 2.2.6, river 0.27.0, scipy 1.17.1, pandas):
    python t19/analysis/exploratory_creation_criteria/creation_criteria.py [--only agrawal]
Runs are written to t19/results_protocol/exploratory_creation_criteria/ (CSVs not tracked).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DEFAULT_OUT = os.path.join(ROOT, "t19", "results_protocol", "exploratory_creation_criteria")


class CreationCriterionRecorder:
    def __init__(self, model, obs, warmup):
        self.model = model
        self.obs = obs
        self.warmup = int(warmup)
        self.rows = []
        inner = model._create_rule          # the RuleObserver wrapper (instance attribute)
        if "_create_rule" not in model.__dict__:
            raise RuntimeError("attach after RuleObserver")
        self._inner = inner
        model._create_rule = self._wrapper

    def _wrapper(self, x, y, sigma):
        m = self.model
        t = self.obs._t
        x = np.asarray(x, dtype=float).ravel()
        if m.K <= 1 or len(m.rules) == 0:
            row = dict(criterion="first", range_low=False, range_high=False, far=False,
                       dist_x=np.nan, dmin=np.nan, dmax=np.nan, nearest=np.nan, sigma_g=float(sigma))
        else:
            mean_norm2 = float(np.sum(m.global_mean ** 2))
            VC = float(np.sqrt(max(2.0 * (m.global_X2 - mean_norm2), 1e-12)))
            SIGMAg = VC / 2.0
            centers = np.stack([r.center for r in m.rules], axis=0)
            dist_centers = np.max(np.abs(centers - m.global_mean), axis=1)
            dist_x = float(np.max(np.abs(x - m.global_mean)))
            r_low = float(np.min(dist_centers)) > dist_x
            r_high = float(np.max(dist_centers)) < dist_x
            cheb = np.max(np.abs(centers - x), axis=1)
            V = float(np.min(cheb))
            far = not (V < SIGMAg)
            if r_low or r_high:
                crit = "range"
            elif far:
                crit = "far"
            else:
                raise AssertionError(f"t={t}: creation with neither criterion true")
            if float(sigma) != SIGMAg:
                raise AssertionError(f"t={t}: sigma passed {sigma} != recomputed sigma_g {SIGMAg}")
            row = dict(criterion=crit, range_low=r_low, range_high=r_high, far=far,
                       dist_x=dist_x, dmin=float(dist_centers.min()), dmax=float(dist_centers.max()),
                       nearest=V, sigma_g=SIGMAg)
        n_events = len(self.obs.events)
        n_before = len(m.rules)
        self._inner(x, y, sigma)
        new = self.obs.events[n_events:]
        outcome = next(e.event for e in new if e.event in ("create_retained", "create_discarded"))
        rid = next(e.rule_id for e in new if e.event in ("create_retained", "create_discarded"))
        self.rows.append(dict(t=t, scored=t >= self.warmup, rule_id=rid, outcome=outcome,
                              n_rules_before=n_before,
                              **row))

    def __call__(self, *a, **k):            # prequential hook (unused)
        return None

    def write(self, outdir):
        with open(os.path.join(outdir, "creation_criteria.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=ROOT, help="repo root (default: this checkout)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", choices=["agrawal", "elec2"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    sys.path.insert(0, os.path.abspath(args.code))
    from t19.common import run_protocol as rp

    cfg, h = rp.load_config()
    runs = rp.plan("main", cfg) + rp.plan("sweep", cfg)
    if args.only:
        runs = [r for r in runs if r["stream"] == args.only]
    factories = [rp.h3_recorder_factory(cfg),
                 lambda model, obs, warmup: (lambda rec: (rec, rec))(CreationCriterionRecorder(model, obs, warmup))]
    for i, r in enumerate(runs, 1):
        key = rp.run_key(r["variant"], r["budget"], r["seed"])
        outdir = os.path.join(args.out, r["stream"], key)
        if os.path.exists(os.path.join(outdir, "summary.json")) and not args.overwrite:
            print(f"[{i}/{len(runs)}] {key} skip", flush=True)
            continue
        s0 = time.time()
        s = rp.run_one(cfg, h, outdir=outdir, limit=args.limit, recorder_factories=factories,
                       h2_enabled=False, **r)
        print(f"[{i}/{len(runs)}] {r['stream']} {key} acc={s['final']['acc_cum']:.4f} "
              f"rules={s['final']['n_rules']} {time.time()-s0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
