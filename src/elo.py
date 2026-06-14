"""Chronological Elo engine for international football.

World Football Elo-style update: tournament-weighted K, margin-of-victory
multiplier, and home-advantage handling via the `neutral` flag. One pass over all
played matches in date order yields a rating time series and current ratings.
"""
from __future__ import annotations
import math
import pandas as pd

INIT_RATING = 1500.0
HOME_ADV = 65.0  # Elo points added to the home side when not on neutral ground

# Tournament importance -> base K factor (World Football Elo conventions).
def k_factor(tournament: str) -> float:
    t = (tournament or "").lower()
    if "world cup" in t and "qualification" not in t:
        return 60.0
    if any(s in t for s in ("euro", "copa américa", "copa america",
                            "african cup", "asian cup", "gold cup", "nations league")) \
            and "qualification" not in t:
        return 50.0
    if "qualification" in t:
        return 40.0
    if "friendly" in t:
        return 20.0
    return 30.0


def _mov_multiplier(goal_diff: int, rating_diff: float) -> float:
    """Margin-of-victory multiplier (FIFA/World Football Elo style)."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0


def compute_elo(history: pd.DataFrame):
    """Run Elo over played matches. Returns (ratings dict, history-with-elo DataFrame).

    history must be sorted-able by date and contain home/away team + scores +
    tournament + neutral.
    """
    df = history.sort_values("date").reset_index(drop=True)
    ratings: dict[str, float] = {}

    pre_home = []
    pre_away = []
    for row in df.itertuples(index=False):
        h, a = row.home_team, row.away_team
        rh = ratings.get(h, INIT_RATING)
        ra = ratings.get(a, INIT_RATING)
        pre_home.append(rh)
        pre_away.append(ra)

        adv = 0.0 if getattr(row, "neutral") else HOME_ADV
        exp_h = 1.0 / (1.0 + 10 ** (-((rh + adv) - ra) / 400.0))

        hs, as_ = row.home_score, row.away_score
        if hs > as_:
            score_h = 1.0
        elif hs < as_:
            score_h = 0.0
        else:
            score_h = 0.5

        k = k_factor(row.tournament)
        mult = _mov_multiplier(int(hs - as_), (rh + adv) - ra)
        delta = k * mult * (score_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    df = df.copy()
    df["elo_home_pre"] = pre_home
    df["elo_away_pre"] = pre_away
    return ratings, df


if __name__ == "__main__":
    from src.load import load_results, split_history

    hist, _, _ = split_history(load_results())
    ratings, _ = compute_elo(hist)
    top = sorted(ratings.items(), key=lambda kv: -kv[1])[:20]
    print("Top 20 Elo (current):")
    for i, (t, r) in enumerate(top, 1):
        print(f"  {i:2d}. {t:<24} {r:7.1f}")
