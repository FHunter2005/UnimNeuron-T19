"""
Rule lifetimes, Kaplan–Meier survival and checkpoint survival (t19/PROTOCOL.md, section 5).

Pure functions over the logger's records, so they work both live (RuleObserver.write)
and on finished runs (events.csv / steps.csv), without re-running a model.

Definitions
- Lifetime of a rule = number of learning steps after its creation step during which it
  was retained: removed at step t_end -> t_end - born_t. A rule removed in the step that
  created it (create_discarded) has lifetime 0.
- A rule still present after the last step is censored, with observed lifetime
  n_steps - born_t (it survived at least that long).
- Checkpoints are the end of the warm-up and the end of every full block of
  `block_size` scored observations. Checkpoint survival = share of the rules present
  at one checkpoint that are still present at the next.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CREATION_TYPES = frozenset({"create_retained", "create_discarded"})
REMOVAL_TYPES = frozenset({"create_discarded", "evict_prior", "merge_removal"})


def _get(rec, key):
    return rec[key] if isinstance(rec, dict) else getattr(rec, key)


def lifetimes(events: Iterable[Any], n_steps: int, warmup: int) -> List[Dict[str, Any]]:
    """One row per rule ever created. `events` are dicts (from events.csv) or RuleEvent objects."""
    born: Dict[int, int] = {}
    end: Dict[int, Tuple[int, str]] = {}
    for e in events:
        t, rid, kind = int(_get(e, "t")), int(_get(e, "rule_id")), str(_get(e, "event"))
        if kind in CREATION_TYPES:
            born[rid] = t
        if kind in REMOVAL_TYPES:
            end[rid] = (t, kind)
    rows = []
    for rid in sorted(born):
        b = born[rid]
        if rid in end:
            t_end, reason = end[rid]
            rows.append(dict(rule_id=rid, born_t=b, end_t=t_end, end_reason=reason,
                             lifetime=t_end - b, censored=False, born_scored=b >= warmup))
        else:
            rows.append(dict(rule_id=rid, born_t=b, end_t=None, end_reason="censored",
                             lifetime=n_steps - b, censored=True, born_scored=b >= warmup))
    return rows


def kaplan_meier(durations: Sequence[float], observed: Sequence[bool]) -> Tuple[np.ndarray, np.ndarray]:
    """Kaplan–Meier estimate. Returns (times, S) with S[i] = survival just after times[i].

    observed[i] is True if rule i's removal was seen (False = censored).
    """
    d = np.asarray(durations, float)
    o = np.asarray(observed, bool)
    times = np.unique(d[o])
    surv, s = [], 1.0
    for t in times:
        at_risk = int((d >= t).sum())
        deaths = int(((d == t) & o).sum())
        s *= 1.0 - deaths / at_risk
        surv.append(s)
    return times, np.asarray(surv, float)


def km_median(times: np.ndarray, surv: np.ndarray) -> Optional[float]:
    """First time at which survival falls to 0.5 or below; None if never reached."""
    idx = np.nonzero(surv <= 0.5)[0]
    return float(times[idx[0]]) if idx.size else None


def checkpoint_times(steps: Sequence[Any], warmup: int, block_size: int) -> List[int]:
    """End of the warm-up, then the last step of every full scored block."""
    scored = [int(_get(s, "t")) for s in steps if str(_get(s, "scored")) == "True"]
    cps = [warmup - 1] if warmup > 0 else []
    cps += [scored[(k + 1) * block_size - 1] for k in range(len(scored) // block_size)]
    return cps


def checkpoint_survival(steps: Sequence[Any], warmup: int, block_size: int) -> List[Dict[str, Any]]:
    """Share of the rules present at each checkpoint that are still present at the next one."""
    ids_at = {int(_get(s, "t")): _get(s, "ids_after") for s in steps}
    cps = [t for t in checkpoint_times(steps, warmup, block_size) if t in ids_at]
    sets = [set(filter(None, str(ids_at[t]).split(";"))) for t in cps]
    out = []
    for (t0, a), (t1, b) in zip(zip(cps, sets), zip(cps[1:], sets[1:])):
        out.append(dict(t_from=t0, t_to=t1, n_from=len(a), n_survived=len(a & b),
                        share=len(a & b) / len(a) if a else None))
    return out


def run_survival_summary(events, steps, warmup: int, block_size: int) -> Dict[str, Any]:
    """Headline lifetime/survival numbers for one run."""
    n_steps = len(steps)
    life = lifetimes(events, n_steps, warmup)
    kept = [r for r in life if r["end_reason"] != "create_discarded"]      # rules that were ever retained
    t_km, s_km = kaplan_meier([r["lifetime"] for r in kept], [not r["censored"] for r in kept])
    cs = [c["share"] for c in checkpoint_survival(steps, warmup, block_size) if c["share"] is not None]
    scored_created = [r for r in life if r["born_scored"]]
    return dict(
        n_rules_created=len(life),
        n_rules_created_scored=len(scored_created),
        n_discarded_scored=sum(r["end_reason"] == "create_discarded" for r in scored_created),
        n_ever_retained=len(kept),
        n_ever_retained_born_scored=sum(r["born_scored"] for r in kept),
        n_censored=sum(r["censored"] for r in life),
        km_median_lifetime_retained=km_median(t_km, s_km),
        mean_lifetime_removed_retained=(float(np.mean([r["lifetime"] for r in kept if not r["censored"]]))
                                        if any(not r["censored"] for r in kept) else None),
        checkpoint_survival_mean=float(np.mean(cs)) if cs else None,
        checkpoint_survival_min=float(np.min(cs)) if cs else None,
        n_checkpoints=len(cs) + 1 if cs else 0,
    )
