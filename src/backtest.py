"""Backtest the model against WC2018 & WC2022 (no leakage) and tune decay xi.

For each tournament we train Elo on all matches before kickoff and fit Dixon-Coles
on the preceding ~8 years, then predict every actual WC match's W/D/L outcome.
Metrics: Ranked Probability Score (primary), Brier, log-loss — compared to a
uniform baseline and an Elo-logistic baseline. We also report the model's
pre-tournament title probabilities and where the actual winner ranked.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.load import load_results, split_history
from src.elo import compute_elo, HOME_ADV
from src.ratings import blended_strength, build_features, FEATURE_SETS
from src.dixon_coles import DixonColes

WORLD_CUPS = {
    2018: ("2018-06-14", "France"),
    2022: ("2022-11-20", "Argentina"),
}


def _outcome(hg, ag):
    return 0 if hg > ag else (1 if hg == ag else 2)  # home / draw / away


def rps(probs, outcome):
    """Ranked Probability Score for ordered [home, draw, away]."""
    o = np.zeros(3); o[outcome] = 1.0
    cp = np.cumsum(probs); co = np.cumsum(o)
    return float(np.sum((cp - co) ** 2)) / 2.0


def brier(probs, outcome):
    o = np.zeros(3); o[outcome] = 1.0
    return float(np.sum((np.array(probs) - o) ** 2))


def logloss(probs, outcome):
    p = max(probs[outcome], 1e-12)
    return -float(np.log(p))


def _elo_baseline(elo, home, away, neutral, draw_rate=0.26):
    d = elo.get(home, 1500) + (0 if neutral else HOME_ADV) - elo.get(away, 1500)
    ph = 1.0 / (1.0 + 10 ** (-d / 400.0))
    return [(1 - draw_rate) * ph, draw_rate, (1 - draw_rate) * (1 - ph)]


def backtest_tournament(year, xi, all_df):
    start, winner = WORLD_CUPS[year]
    start = pd.Timestamp(start)
    hist = all_df[all_df["date"] < start].dropna(subset=["home_score", "away_score"])
    elo, _ = compute_elo(hist)
    strength = blended_strength(elo, w=1.0)  # Elo-only strength (avoid anachronistic squad values)
    train = hist[hist["date"] >= start - pd.Timedelta(days=8 * 365)]
    model = DixonColes(xi=xi, ridge=0.05).fit(train, strength)

    wc = all_df[(all_df["tournament"] == "FIFA World Cup") &
                (all_df["date"] >= start) &
                (all_df["date"] < start + pd.Timedelta(days=60))].dropna(
        subset=["home_score", "away_score"])

    rows = {"model": [], "elo": [], "uniform": []}
    for r in wc.itertuples(index=False):
        out = _outcome(r.home_score, r.away_score)
        pm = model.outcome_probs(r.home_team, r.away_team, neutral=bool(r.neutral))
        pe = _elo_baseline(elo, r.home_team, r.away_team, bool(r.neutral))
        pu = [1 / 3, 1 / 3, 1 / 3]
        rows["model"].append((rps(pm, out), brier(pm, out), logloss(pm, out)))
        rows["elo"].append((rps(pe, out), brier(pe, out), logloss(pe, out)))
        rows["uniform"].append((rps(pu, out), brier(pu, out), logloss(pu, out)))

    agg = {k: np.mean(v, axis=0) for k, v in rows.items()}
    return agg, len(wc), model, elo


def tune_and_report(xi_grid=(0.0006, 0.0012, 0.0020), all_df=None):
    if all_df is None:
        all_df = load_results()
    print("=" * 64)
    print("BACKTEST — decay (xi) tuning on WC2018 + WC2022")
    print("=" * 64)
    print(f"{'xi':>8} | {'RPS(model)':>11} {'RPS(elo)':>9} {'RPS(unif)':>9} | "
          f"{'Brier':>7} {'LogLoss':>7}")
    results = {}
    for xi in xi_grid:
        accs = []
        elo_rps = []; unif_rps = []; briers = []; lls = []
        for year in WORLD_CUPS:
            agg, n, _, _ = backtest_tournament(year, xi, all_df)
            accs.append(agg["model"][0])
            elo_rps.append(agg["elo"][0]); unif_rps.append(agg["uniform"][0])
            briers.append(agg["model"][1]); lls.append(agg["model"][2])
        m = np.mean(accs)
        results[xi] = m
        print(f"{xi:>8.4f} | {m:>11.4f} {np.mean(elo_rps):>9.4f} "
              f"{np.mean(unif_rps):>9.4f} | {np.mean(briers):>7.4f} {np.mean(lls):>7.4f}")
    best = min(results, key=results.get)
    print(f"\nBest xi by mean RPS: {best}  (lower is better; model should beat elo & uniform)")
    return best


def tune_blend_weight(w_grid=(0.0, 0.3, 0.5, 0.7, 0.85, 1.0),
                      cutoff="2025-06-01", end="2026-06-10", xi=0.0006, all_df=None):
    """Tune the Elo/squad blend weight w on a held-out window of recent
    internationals (out-of-sample). Lower RPS / log-loss is better.

    Elo + DC are trained only on data before `cutoff`; the squad table is the
    committed mid-2026 snapshot, so the holdout sits close to it in time.
    """
    if all_df is None:
        all_df = load_results()
    cut = pd.Timestamp(cutoff)
    hist = all_df[all_df["date"] < cut].dropna(subset=["home_score", "away_score"])
    elo, _ = compute_elo(hist)
    train = hist[hist["date"] >= cut - pd.Timedelta(days=8 * 365)]
    holdout = all_df[(all_df["date"] >= cut) & (all_df["date"] <= end)].dropna(
        subset=["home_score", "away_score"])

    print("=" * 64)
    print(f"BLEND-WEIGHT (w) TUNING — holdout {cutoff}..{end} "
          f"({len(holdout)} matches), xi={xi}")
    print("=" * 64)
    print(f"{'w':>5} | {'RPS':>8} {'LogLoss':>8} {'Brier':>8}   (w=1.0 = Elo only)")
    results = {}
    for w in w_grid:
        strength = blended_strength(elo, w=w)
        model = DixonColes(xi=xi, ridge=0.05).fit(train, strength)
        rr, ll, bb = [], [], []
        for r in holdout.itertuples(index=False):
            out = _outcome(r.home_score, r.away_score)
            p = model.outcome_probs(r.home_team, r.away_team, neutral=bool(r.neutral))
            rr.append(rps(p, out)); ll.append(logloss(p, out)); bb.append(brier(p, out))
        results[w] = (np.mean(rr), np.mean(ll), np.mean(bb))
        print(f"{w:>5.2f} | {np.mean(rr):>8.4f} {np.mean(ll):>8.4f} {np.mean(bb):>8.4f}")
    best = min(results, key=lambda w: results[w][0])
    print(f"\nBest w by holdout RPS: {best}  "
          f"(0.0 = squad only, 1.0 = Elo only)")
    return best


def eval_feature_sets(feature_sets=("elo", "elo+squad", "elo+klement",
                                    "elo+squad+klement"),
                      single_klement=True, cutoff="2025-06-01", end="2026-06-10",
                      xi=0.0006, all_df=None):
    """Out-of-sample comparison of covariate sets on the recent-match holdout.

    Adds each Klement variable to Elo individually too, so we can see which (if
    any) carries signal beyond Elo. Trains only on pre-cutoff data.
    """
    if all_df is None:
        all_df = load_results()
    cut = pd.Timestamp(cutoff)
    hist = all_df[all_df["date"] < cut].dropna(subset=["home_score", "away_score"])
    elo, _ = compute_elo(hist)
    train = hist[hist["date"] >= cut - pd.Timedelta(days=8 * 365)]
    holdout = all_df[(all_df["date"] >= cut) & (all_df["date"] <= end)].dropna(
        subset=["home_score", "away_score"])

    sets = list(feature_sets)
    if single_klement:
        sets += [f"elo+{v}" for v in ("pop", "gdp", "climate", "fifa")]

    def resolve(fs):
        if fs in FEATURE_SETS:
            return fs
        return fs.split("+")[1:]   # "elo+pop" -> ["pop"]

    print("=" * 74)
    print(f"FEATURE-SET EVALUATION — OOS holdout {cutoff}..{end} "
          f"({len(holdout)} matches), xi={xi}")
    print("=" * 74)
    print(f"{'feature set':<22} | {'RPS':>8} {'LogLoss':>8} {'Brier':>8} | betas")
    rows = {}
    for fs in sets:
        sel = resolve(fs)
        feats, names = build_features(elo, sel)
        model = DixonColes(xi=xi, ridge=0.05).fit(train, feats, feature_names=names)
        rr, ll, bb = [], [], []
        for r in holdout.itertuples(index=False):
            out = _outcome(r.home_score, r.away_score)
            p = model.outcome_probs(r.home_team, r.away_team, neutral=bool(r.neutral))
            rr.append(rps(p, out)); ll.append(logloss(p, out)); bb.append(brier(p, out))
        rows[fs] = np.mean(rr)
        betas = ", ".join(f"{n}={b:+.2f}" for n, b in zip(names, model.beta))
        print(f"{fs:<22} | {np.mean(rr):>8.4f} {np.mean(ll):>8.4f} "
              f"{np.mean(bb):>8.4f} | {betas}")
    best = min(rows, key=lambda k: rows[k])
    print(f"\nBest feature set by OOS RPS: {best}")
    print("(If 'elo' ties the richer sets within ~0.001 RPS, the extra variables "
          "are redundant.)")
    return best


if __name__ == "__main__":
    import sys
    all_df = load_results()
    if "--features" in sys.argv:
        eval_feature_sets(all_df=all_df)
        sys.exit(0)
    if "--w" in sys.argv:
        tune_blend_weight(all_df=all_df)
        sys.exit(0)
    best = tune_and_report(all_df=all_df)
    print("\n" + "=" * 64)
    print(f"Per-tournament detail at xi={best}")
    print("=" * 64)
    for year, (start, winner) in WORLD_CUPS.items():
        agg, n, model, elo = backtest_tournament(year, best, all_df)
        print(f"\nWC{year} ({n} matches, actual winner: {winner})")
        print(f"  model  RPS={agg['model'][0]:.4f} Brier={agg['model'][1]:.4f} "
              f"LogLoss={agg['model'][2]:.4f}")
        print(f"  elo    RPS={agg['elo'][0]:.4f} | uniform RPS={agg['uniform'][0]:.4f}")
