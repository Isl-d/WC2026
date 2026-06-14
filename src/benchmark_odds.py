"""Benchmark model title probabilities against bookmaker odds (sanity check only)."""
from __future__ import annotations
import numpy as np

from config.odds_2026 import TITLE_ODDS_AMERICAN
from config.tournaments import implied_prob_from_american


def market_probs():
    """Vig-free implied title probabilities from the odds snapshot."""
    raw = {t: implied_prob_from_american(o) for t, o in TITLE_ODDS_AMERICAN.items()}
    s = sum(raw.values())
    return {t: p / s for t, p in raw.items()}


def compare(sim_rows):
    """Return a list of dicts comparing model vs market for ranked teams."""
    mkt = market_probs()
    model = {r["team"]: r["Champion"] for r in sim_rows}
    teams = sorted(model, key=lambda t: -model[t])
    out = []
    for t in teams:
        out.append({"team": t, "model": model[t], "market": mkt.get(t, 0.0)})
    # correlation on the overlapping, non-trivial set
    pairs = [(model[t], mkt[t]) for t in model if t in mkt and mkt[t] > 0]
    if len(pairs) >= 3:
        a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
        corr = float(np.corrcoef(a, b)[0, 1])
        # rank correlation (Spearman) too
        ra = a.argsort().argsort(); rb = b.argsort().argsort()
        scorr = float(np.corrcoef(ra, rb)[0, 1])
    else:
        corr = scorr = float("nan")
    return out, corr, scorr
