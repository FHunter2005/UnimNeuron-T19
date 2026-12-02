"""
Rule-structure observer for the Safe UnimNeuron model (T19, logger part 1).

Attaches to one EvolvingNeuroFuzzyUnimSafe instance without changing its source.
It wraps two methods on that instance, `_create_rule` and `_maybe_merge_last_rule`,
because every change to the rule base goes through them. Comparing `model.rules`
before and after a whole step would miss a rule that is created and evicted in the
same call, since the list then looks unchanged.

What it records (see t19/PROTOCOL.md, section 5):
- a stable integer ID for every rule, assigned at creation and never reused
  (a merge keeps the absorbing rule's ID);
- one event per structural change: create_retained, create_discarded, evict_prior,
  merge_removal;
- one row per learning step with the rule count before/after and the IDs retained;
- churn per 1,000 scored observations, overall and per block.

Usage in a prequential loop:

    obs = RuleObserver(model, warmup=200)
    for t in range(n):
        if t >= warmup:
            y_hat = model.predict(X[t:t+1])        # predict first
        obs.begin_step(t)
        model.partial_fit(X[t:t+1], y[t:t+1])      # then learn
        # (NO_W: enforce_no_w(model) here; it changes no structure)
        obs.end_step()
    obs.write(outdir)

The observer never stores attributes on rule objects and never changes model state.
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

# Imported both as a top-level module (t19/ on sys.path) and as t19.rule_logger (run_h2.py).
if __package__:
    from . import survival
else:
    import survival

EVENT_TYPES = ("create_retained", "create_discarded", "evict_prior", "merge_removal")
# A create_discarded event is one creation and one removal (PROTOCOL.md section 5).
CREATION_TYPES = frozenset({"create_retained", "create_discarded"})
REMOVAL_TYPES = frozenset({"create_discarded", "evict_prior", "merge_removal"})


@dataclass
class RuleEvent:
    t: int                       # 0-based stream position of the learning step
    scored: bool                 # False during the warm-up
    event: str                   # one of EVENT_TYPES
    rule_id: int                 # rule created or removed
    related_id: Optional[int]    # evict_prior: the new rule that caused it; create_retained: the rule it evicted;
                                 # merge_removal: the absorbing rule
    support: int                 # rule support at the time of the event
    age: int                     # steps since the rule's creation (0 for create_*)
    n_before: int                # retained count before the wrapped call
    n_after: int                 # retained count after the wrapped call
    detail: str = ""             # e.g. "absorbed_not_newest" for merges after an eviction


@dataclass
class StepRecord:
    t: int
    scored: bool
    n_before: int
    n_after: int
    n_created: int
    n_removed: int
    ids_after: str               # retained IDs in model.rules order, ";"-separated


class RuleObserver:
    def __init__(self, model: Any, warmup: int = 200):
        if not hasattr(model, "rules") or not hasattr(model, "_create_rule"):
            raise TypeError("model does not look like EvolvingNeuroFuzzyUnimSafe")
        self.model = model
        self.warmup = int(warmup)

        self._next_id = 0
        # Rules are dataclasses with eq=True, so they are unhashable. Key on the
        # memory address and keep a strong reference to every rule ever seen, so the
        # address of a registered rule can never be recycled for a different rule.
        self._id_of: Dict[int, int] = {}
        self._obj_of: Dict[int, Any] = {}
        self.born: Dict[int, int] = {}       # rule_id -> t of creation
        self.removed_at: Dict[int, int] = {} # rule_id -> t of removal

        self.events: List[RuleEvent] = []
        self.steps: List[StepRecord] = []
        self.checkpoint_rows: List[Dict[str, Any]] = []

        # Time spent in observer code, excluding the wrapped original calls (PROTOCOL.md
        # section 5). Wrapper time is spent inside partial_fit, so the runner subtracts it
        # from the partial_fit time to get model time; begin/end_step time is outside it.
        self.overhead_wrappers_s = 0.0
        self.overhead_steps_s = 0.0

        self._t: Optional[int] = None
        self._step_n_before = 0
        self._step_created = 0
        self._step_removed = 0

        for r in model.rules:                # rules that exist before attaching
            self._register(r, t=-1)
        self._attach()

    # ------------------------------------------------------------------ IDs

    def _register(self, obj: Any, t: int) -> int:
        rid = self._next_id
        self._next_id += 1
        self._id_of[id(obj)] = rid
        self._obj_of[rid] = obj
        self.born[rid] = t
        return rid

    def _rid(self, obj: Any) -> int:
        try:
            return self._id_of[id(obj)]
        except KeyError:
            raise RuntimeError("rule entered model.rules without passing through the observer") from None

    def ids_in_order(self) -> List[int]:
        """Rule IDs aligned with model.rules (for H2/H3 activations)."""
        return [self._rid(r) for r in self.model.rules]

    # ------------------------------------------------------------- wrapping

    def _attach(self) -> None:
        m = self.model
        # Bound methods of the class; instance attributes shadow them, so the
        # model's own calls (self._create_rule(...)) go through the wrappers.
        self._orig_create = type(m)._create_rule.__get__(m)
        self._orig_merge = type(m)._maybe_merge_last_rule.__get__(m)
        m._create_rule = self._create_wrapper
        m._maybe_merge_last_rule = self._merge_wrapper

    def detach(self) -> None:
        for name in ("_create_rule", "_maybe_merge_last_rule"):
            self.model.__dict__.pop(name, None)

    def _require_step(self) -> int:
        if self._t is None:
            raise RuntimeError("structural change outside begin_step()/end_step()")
        return self._t

    def _log(self, **kw) -> None:
        t = kw["t"]
        ev = RuleEvent(scored=t >= self.warmup, **kw)
        self.events.append(ev)
        if ev.event in CREATION_TYPES:
            self._step_created += 1
        if ev.event in REMOVAL_TYPES:
            self._step_removed += 1
            self.removed_at[ev.rule_id] = t

    def _timed(self, inner, *args):
        """Run inner(orig_elapsed_holder, *args) and add its time minus the original call to overhead."""
        start = time.perf_counter()
        holder = [0.0]
        try:
            inner(holder, *args)
        finally:
            self.overhead_wrappers_s += time.perf_counter() - start - holder[0]

    def _call_orig(self, holder, fn, *args, **kw):
        s = time.perf_counter()
        try:
            return fn(*args, **kw)
        finally:
            holder[0] += time.perf_counter() - s

    def _create_wrapper(self, x, y, sigma):
        self._timed(self._create_inner, x, y, sigma)

    def _merge_wrapper(self):
        self._timed(self._merge_inner)

    def _create_inner(self, holder, x, y, sigma):
        t = self._require_step()
        before = list(self.model.rules)
        before_addr = {id(o) for o in before}
        self._call_orig(holder, self._orig_create, x, y, sigma=sigma)
        after = self.model.rules
        after_addr = {id(o) for o in after}

        new_objs = [o for o in after if id(o) not in before_addr]
        removed = [o for o in before if id(o) not in after_addr]
        n_b, n_a = len(before), len(after)

        if new_objs:
            assert len(new_objs) == 1 and len(removed) <= 1
            new = new_objs[0]
            nid = self._register(new, t)
            evicted_id = self._rid(removed[0]) if removed else None
            self._log(t=t, event="create_retained", rule_id=nid, related_id=evicted_id,
                      support=int(new.support), age=0, n_before=n_b, n_after=n_a,
                      detail="replacement" if removed else "")
            for o in removed:
                rid = self._rid(o)
                self._log(t=t, event="evict_prior", rule_id=rid, related_id=nid,
                          support=int(o.support), age=t - self.born[rid], n_before=n_b, n_after=n_a)
        else:
            # The new rule was the least-supported one and was deleted inside the call.
            assert not removed and n_a == n_b
            nid = self._next_id
            self._next_id += 1
            self.born[nid] = t
            self._log(t=t, event="create_discarded", rule_id=nid, related_id=None,
                      support=1, age=0, n_before=n_b, n_after=n_a)

    def _merge_inner(self, holder):
        t = self._require_step()
        before = list(self.model.rules)
        support_before = {id(o): int(o.support) for o in before}
        self._call_orig(holder, self._orig_merge)
        after = self.model.rules
        after_addr = {id(o) for o in after}
        removed = [o for o in before if id(o) not in after_addr]
        if not removed:
            return
        assert len(removed) == 1
        gone = removed[0]
        gid = self._rid(gone)
        absorbers = [o for o in after if int(o.support) != support_before[id(o)]]
        aid = self._rid(absorbers[0]) if len(absorbers) == 1 else None
        # The Safe model always absorbs the *last* rule. After an eviction that can be
        # an old rule rather than the one just created; flag it.
        newest = max(self._rid(o) for o in before)
        self._log(t=t, event="merge_removal", rule_id=gid, related_id=aid,
                  support=support_before[id(gone)], age=t - self.born[gid],
                  n_before=len(before), n_after=len(after),
                  detail="" if gid == newest else "absorbed_not_newest")

    # ---------------------------------------------------------------- steps

    def begin_step(self, t: int) -> None:
        start = time.perf_counter()
        try:
            self._begin_step(t)
        finally:
            self.overhead_steps_s += time.perf_counter() - start

    def end_step(self) -> StepRecord:
        start = time.perf_counter()
        try:
            return self._end_step()
        finally:
            self.overhead_steps_s += time.perf_counter() - start

    @property
    def overhead_s(self) -> float:
        return self.overhead_wrappers_s + self.overhead_steps_s

    def _begin_step(self, t: int) -> None:
        if self._t is not None:
            raise RuntimeError("begin_step() called twice without end_step()")
        self._t = int(t)
        self._step_n_before = len(self.model.rules)
        self._step_created = 0
        self._step_removed = 0

    def _end_step(self) -> StepRecord:
        t = self._require_step()
        n_after = len(self.model.rules)
        # Pilot check 2: accounting identity at every step.
        if n_after != self._step_n_before + self._step_created - self._step_removed:
            raise AssertionError(
                f"t={t}: count {self._step_n_before} + {self._step_created} created "
                f"- {self._step_removed} removed != {n_after}")
        rec = StepRecord(t=t, scored=t >= self.warmup, n_before=self._step_n_before,
                         n_after=n_after, n_created=self._step_created,
                         n_removed=self._step_removed,
                         ids_after=";".join(map(str, self.ids_in_order())))
        self.steps.append(rec)
        self._t = None
        return rec

    # ---------------------------------------------------------------- churn

    def churn_summary(self, block_size: int = 500) -> Dict[str, Any]:
        """Churn per 1,000 scored observations, overall, by type and per block.

        Warm-up events are logged but excluded. Blocks are consecutive runs of
        `block_size` scored steps; the last block is marked partial if shorter.
        """
        scored_steps = [s for s in self.steps if s.scored]
        n_scored = len(scored_steps)
        scored_events = [e for e in self.events if e.scored]
        creations = sum(e.event in CREATION_TYPES for e in scored_events)
        removals = sum(e.event in REMOVAL_TYPES for e in scored_events)
        by_type = {k: sum(e.event == k for e in scored_events) for k in EVENT_TYPES}

        def per_1000(c: int, n: int) -> Optional[float]:
            return 1000.0 * c / n if n else None

        blocks = []
        if n_scored:
            first_t = scored_steps[0].t
            n_blocks = (n_scored + block_size - 1) // block_size
            counts = [[0, 0] for _ in range(n_blocks)]   # creations, removals
            for e in scored_events:
                b = (e.t - first_t) // block_size
                counts[b][0] += e.event in CREATION_TYPES
                counts[b][1] += e.event in REMOVAL_TYPES
            for b, (c, r) in enumerate(counts):
                n_b = min(block_size, n_scored - b * block_size)
                blocks.append(dict(block=b, t_start=first_t + b * block_size,
                                   n_obs=n_b, partial=n_b < block_size,
                                   creations=c, removals=r,
                                   churn_per_1000=per_1000(c + r, n_b)))

        return dict(n_scored=n_scored, creations=creations, removals=removals,
                    churn_per_1000=per_1000(creations + removals, n_scored),
                    events_by_type=by_type, n_rules_ever=self._next_id, blocks=blocks)

    # --------------------------------------------------------------- output

    def write(self, outdir: str, prefix: str = "", block_size: int = 500) -> Dict[str, str]:
        os.makedirs(outdir, exist_ok=True)
        paths = {k: os.path.join(outdir, f"{prefix}{k}") for k in
                 ("events.csv", "steps.csv", "churn_summary.json")}
        for key, rows, cls in (("events.csv", self.events, RuleEvent),
                               ("steps.csv", self.steps, StepRecord)):
            with open(paths[key], "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(cls.__dataclass_fields__))
                w.writeheader()
                for r in rows:
                    w.writerow(asdict(r))
        with open(paths["churn_summary.json"], "w", encoding="utf-8") as f:
            json.dump(self.churn_summary(block_size), f, indent=2)

        # Lifetimes (one row per rule ever created), from the same events.
        paths["lifetimes.csv"] = os.path.join(outdir, f"{prefix}lifetimes.csv")
        life = survival.lifetimes(self.events, len(self.steps), self.warmup)
        with open(paths["lifetimes.csv"], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rule_id", "born_t", "end_t", "end_reason",
                                              "lifetime", "censored", "born_scored"])
            w.writeheader()
            w.writerows(life)

        if self.checkpoint_rows:
            paths["checkpoints.csv"] = os.path.join(outdir, f"{prefix}checkpoints.csv")
            with open(paths["checkpoints.csv"], "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.checkpoint_rows[0]))
                w.writeheader()
                w.writerows(self.checkpoint_rows)
        return paths

    # ----------------------------------------------------------- checkpoints

    def checkpoint(self, t: int) -> int:
        """Snapshot every retained rule (PROTOCOL.md section 5: feature weights at checkpoints).

        Call between steps (after end_step). Reads the rules only; never changes them.
        Returns the number of rules recorded.
        """
        if self._t is not None:
            raise RuntimeError("checkpoint() inside an open step")
        start = time.perf_counter()
        try:
            ids = self.ids_in_order()
            for rid, r in zip(ids, self.model.rules):
                probs = np.asarray(r.class_probs(), float)
                row = dict(t=int(t), scored=int(t) >= self.warmup, rule_id=rid,
                           age=int(t) - self.born[rid], support=int(r.support), sigma=float(r.sigma),
                           purity=float(probs.max()), preferred_class=int(probs.argmax()),
                           class_counts=";".join(f"{v:.6g}" for v in np.asarray(r.class_counts, float)),
                           w=";".join(f"{v:.6g}" for v in np.asarray(r.w, float)),
                           center=";".join(f"{v:.6g}" for v in np.asarray(r.center, float)))
                self.checkpoint_rows.append(row)
            return len(ids)
        finally:
            self.overhead_steps_s += time.perf_counter() - start
