"""Blend Elo ratings with squad-strength into a single z-scored team strength.

The blended strength enters the Dixon-Coles linear predictor as a fixed covariate
(see src/dixon_coles.py), injecting both long-run match-result strength (Elo) and
current squad quality (market value) that recent results alone may miss.
"""
from __future__ import annotations
import numpy as np

from config.squad_strength import all_values
from config import fundamentals as F


def _zscore(d: dict) -> dict:
    vals = np.array(list(d.values()), dtype=float)
    mu, sd = vals.mean(), vals.std()
    sd = sd if sd > 1e-9 else 1.0
    return {k: (v - mu) / sd for k, v in d.items()}


# --- feature column registry: name -> (raw dict provider, log-scale?) ---------
def _squad_raw():
    return all_values()


_FEATURE_PROVIDERS = {
    "squad":   (_squad_raw, True),            # market value (heavy-tailed)
    "pop":     (F.population, True),          # population (heavy-tailed)
    "gdp":     (F.gdp_per_capita, True),      # GDP per capita (heavy-tailed)
    "climate": (F.climate_lat, False),        # |latitude|, cooler = higher
    "fifa":    (F.fifa_rank_pts, False),      # FIFA ranking points
}

# named bundles of non-Elo features (Elo is always feature 0)
FEATURE_SETS = {
    "elo":               [],
    "elo+squad":         ["squad"],
    "elo+klement":       ["pop", "gdp", "climate", "fifa"],
    "elo+squad+klement": ["squad", "pop", "gdp", "climate", "fifa"],
    "all":               ["squad", "pop", "gdp", "climate", "fifa"],
}


def _feature_z(name: str) -> dict:
    provider, logscale = _FEATURE_PROVIDERS[name]
    raw = provider()
    if logscale:
        raw = {k: np.log(v) for k, v in raw.items() if v and v > 0}
    return _zscore(raw)


def build_features(elo: dict, feature_set="elo+squad"):
    """Return (features, names) where features = {team: np.ndarray(k)} and names
    is the ordered feature list. Elo z-score is always column 0; the rest are
    selected by `feature_set` (a key of FEATURE_SETS or an explicit list of
    provider names). Missing values for a team -> 0 (the standardized mean).
    """
    extras = FEATURE_SETS[feature_set] if isinstance(feature_set, str) else list(feature_set)
    names = ["elo"] + extras
    cols = {"elo": _zscore(elo)}
    for name in extras:
        cols[name] = _feature_z(name)

    teams = set(elo)
    features = {}
    for t in teams:
        features[t] = np.array([cols[n].get(t, 0.0) for n in names], dtype=float)
    return features, names


def blended_strength(elo: dict, w: float = 0.7) -> dict:
    """strength_z = w * elo_z + (1-w) * squad_z.

    squad_z uses log market value (heavy-tailed). Teams missing from the squad
    table fall back to their Elo z-score only.
    """
    elo_z = _zscore(elo)
    squad = all_values()
    squad_log = {k: np.log(v) for k, v in squad.items()}
    squad_z = _zscore(squad_log)

    out = {}
    for team, ez in elo_z.items():
        if team in squad_z:
            out[team] = w * ez + (1.0 - w) * squad_z[team]
        else:
            out[team] = ez
    return out


if __name__ == "__main__":
    from src.load import load_results, split_history
    from src.elo import compute_elo

    hist, _, _ = split_history(load_results())
    elo, _ = compute_elo(hist)
    feats, names = build_features(elo, "all")
    print("feature columns:", names)
    for t in ["Spain", "Argentina", "Brazil", "Norway", "DR Congo", "Qatar"]:
        vec = ", ".join(f"{n}={v:+.2f}" for n, v in zip(names, feats[t]))
        print(f"  {t:<12} {vec}")
