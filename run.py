"""WC2026 winner prediction — end-to-end pipeline.

Usage:
    python run.py --sims 20000
    python run.py --sims 2000 --quick        # fast smoke run
    python run.py --backtest                 # validation + xi tuning only
"""
from __future__ import annotations
import argparse
import time

from src.load import wc2026_bundle
from src.elo import compute_elo
from src.ratings import build_features, FEATURE_SETS
from src.dixon_coles import DixonColes
from src.simulate import Simulator
from src import report
from src.benchmark_odds import compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=250000)
    ap.add_argument("--xi", type=float, default=0.0006, help="time-decay (tuned on backtest)")
    ap.add_argument("--features", default="elo+squad",
                    choices=list(FEATURE_SETS),
                    help="covariate set (measured best: elo+squad; Klement vars are redundant)")
    ap.add_argument("--quick", action="store_true", help="fewer sims, skip figures")
    ap.add_argument("--no-injuries", action="store_true",
                    help="ignore current injury/availability adjustments")
    ap.add_argument("--backtest", action="store_true", help="run backtest + tuning and exit")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.backtest:
        from src.backtest import tune_and_report
        tune_and_report()
        return

    t0 = time.time()
    print("Loading data ...")
    b = wc2026_bundle()
    print(f"  history={len(b['history']):,} matches | WC2026: "
          f"{len(b['wc26_played'])} played, {len(b['wc26_scheduled'])} scheduled")

    print("Computing Elo + features ...")
    elo, _ = compute_elo(b["history"])

    # apply current squad-availability (injury/suspension) adjustments to the
    # 2026 teams' Elo — the one signal match history cannot know.
    if not args.no_injuries:
        from config.availability import elo_adjustments, summary
        for t, adj in elo_adjustments().items():
            if t in elo:
                elo[t] += adj
        print("Applied injury/availability adjustments (Elo pts):")
        for team, pen, players in summary()[:6]:
            print(f"    {team:<14} {pen:+5.0f}  ({', '.join(players)})")

    feats, names = build_features(elo, args.features)

    print(f"Fitting Dixon-Coles (xi={args.xi}, features={args.features}) ...")
    recent = b["history"][b["history"]["date"] >= "2016-01-01"]
    model = DixonColes(xi=args.xi, ridge=0.05).fit(recent, feats, feature_names=names)
    betas = ", ".join(f"{n}={bb:+.2f}" for n, bb in zip(names, model.beta))
    print(f"  mu0={model.params[0]:.3f} home={model.params[1]:.3f} | "
          f"teams={len(model.teams)} | betas: {betas}")

    n = 3000 if args.quick else args.sims
    print(f"Simulating tournament ({n:,} runs, live mode) ...")
    sim = Simulator(model, b["groups"], b["wc26_played"], seed=args.seed)
    rows = sim.simulate(n)
    bracket = sim.expected_bracket()

    # outputs
    standings = report.save_group_standings(rows, b["groups"])
    odds = report.save_title_odds(rows)
    report.save_bracket_text(bracket)
    if not args.quick:
        report.save_bracket_figure(bracket, rows)
        from src import viz
        as_of = b["wc26_played"]["date"].max().strftime("%d %b %Y")
        viz.set_stamp(f"Model prediction · data through {as_of} · "
                      f"{n:,} simulations · features={args.features}")
        print("Rendering stage images (flags + scores) ...")
        viz.render_title_odds(rows)
        viz.render_group_stage(model, b["groups"], b["wc26_played"], rows)
        viz.render_all_knockouts(bracket, model)

    cmp_rows, corr, scorr = compare(rows)

    # console summary
    print("\n" + "=" * 60)
    print("TITLE PROBABILITIES (top 12)")
    print("=" * 60)
    print(odds.head(12).to_string(index=False))

    print("\n" + "=" * 60)
    print("MODEL vs MARKET (top 10 by model)")
    print("=" * 60)
    print(f"{'team':<22}{'model%':>8}{'market%':>9}")
    for r in cmp_rows[:10]:
        print(f"{r['team']:<22}{r['model']*100:>8.1f}{r['market']*100:>9.1f}")
    print(f"\nPearson corr (model vs market): {corr:.3f} | Spearman: {scorr:.3f}")

    print("\n" + "=" * 60)
    champ = bracket["Champion"]
    cp = next(r["champion_%"] for r in odds.to_dict("records") if r["team"] == champ)
    print(f"  PREDICTED WC2026 CHAMPION:  {champ}  ({cp:.1f}% title prob)")
    print(f"  PREDICTED BRONZE MEDAL:     {bracket['Bronze']}")
    print("=" * 60)
    print(f"\nOutputs written to outputs/  |  done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
