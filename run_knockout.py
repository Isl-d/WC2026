"""WC2026 knockout-mode forecast (group stage complete, R32 underway).

Simulates from the real Round-of-32 bracket (config/knockout_2026.py), fixing the R32
matches that already have a final result and Monte-Carlo simulating the rest to the Final.

Usage:  python run_knockout.py --sims 250000
"""
from __future__ import annotations
import argparse
import time
import pandas as pd

from src.load import load_results, split_history
from src.elo import compute_elo
from src.ratings import build_features
from src.dixon_coles import DixonColes
from src.knockout import KnockoutSim
from src import viz
from config import knockout_2026 as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=250000)
    ap.add_argument("--xi", type=float, default=0.0006)
    ap.add_argument("--features", default="elo+squad")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-injuries", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Knockout mode — bracket as of {K.AS_OF}")
    hist, _, _ = split_history(load_results())
    elo, _ = compute_elo(hist)
    if not args.no_injuries:
        from config.availability import elo_adjustments
        for t, adj in elo_adjustments().items():
            if t in elo:
                elo[t] += adj

    feats, names = build_features(elo, args.features)
    recent = hist[hist["date"] >= "2016-01-01"]
    model = DixonColes(xi=args.xi, ridge=0.05).fit(recent, feats, feature_names=names)

    sim = KnockoutSim(model, K.R32_BRACKET, K.KNOWN_RESULTS, seed=args.seed)
    n_fixed = len(sim.fixed_result_mids())
    print(f"Bracket: {n_fixed} matches already decided (R32→QF), "
          f"remaining simulated | {args.sims:,} sims")
    rows = sim.simulate(args.sims)
    bracket = sim.favourite_bracket()

    # title-odds table
    df = pd.DataFrame([{
        "team": r["team"],
        "champion_%": round(r["Champion"] * 100, 2),
        "bronze_%": round(r["Bronze"] * 100, 2),
        "final_%": round(r["Final"] * 100, 2),
        "semi_%": round(r["SF"] * 100, 2),
        "quarter_%": round(r["QF"] * 100, 2),
        "r16_%": round(r["R16"] * 100, 2),
    } for r in rows]).sort_values("champion_%", ascending=False)
    df.to_csv("outputs/title_odds.csv", index=False)

    # images
    viz.set_stamp(f"Knockout-mode forecast · bracket as of {K.AS_OF} · "
                  f"{args.sims:,} simulations · Elo through 14 Jun")
    qthirds = {g[2][0] for g in K.GROUP_STANDINGS.values()
               if g[2][0] in sim.teams}
    print("Rendering images ...")
    viz.render_final_groups(K.GROUP_STANDINGS, qthirds)
    viz.render_title_odds(rows)
    viz.render_all_knockouts(bracket, model)

    print("\n" + "=" * 60)
    print("TITLE PROBABILITIES (top 12)")
    print("=" * 60)
    print(df.head(12).to_string(index=False))
    champ = bracket["Champion"]
    cp = next(r["champion_%"] for r in df.to_dict("records") if r["team"] == champ)
    print("\n" + "=" * 60)
    print(f"  MOST-LIKELY PATH CHAMPION:  {champ}  ({cp:.1f}%)")
    print(f"  HIGHEST TITLE PROBABILITY:  {df.iloc[0]['team']} ({df.iloc[0]['champion_%']}%)")
    print(f"  BRONZE (path):              {bracket['Bronze']}")
    print("=" * 60)
    print(f"\nOutputs -> outputs/  |  done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
