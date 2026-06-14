"""Ingest, clean, and structure the data.

- Loads results.csv + shootouts.csv, normalizes names, parses dates.
- Splits played history from WC2026 fixtures (played vs scheduled).
- Reconstructs the 12 WC2026 groups from fixture pairings (connected components)
  and assigns letters A-L via the seeded anchor teams, validating membership.
"""
from __future__ import annotations
import os
import pandas as pd

from config.name_map import canon
from config.tournaments import WC2026_ANCHORS

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _require(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Download results.csv + shootouts.csv from the Kaggle "
            "dataset (martj42/international-football-results...) into data/."
        )


def load_results() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "results.csv")
    _require(path)
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team"] = df["home_team"].map(canon)
    df["away_team"] = df["away_team"].map(canon)
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    for c in ("home_score", "away_score"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_shootouts() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "shootouts.csv")
    _require(path)
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("home_team", "away_team", "winner"):
        df[c] = df[c].map(canon)
    return df


def split_history(df: pd.DataFrame):
    """Return (history, wc2026_played, wc2026_scheduled)."""
    played = df.dropna(subset=["home_score", "away_score"]).copy()
    wc26 = df[(df["tournament"] == "FIFA World Cup") & (df["date"] >= "2026-06-01")].copy()
    wc26_played = wc26.dropna(subset=["home_score", "away_score"]).copy()
    wc26_sched = wc26[wc26["home_score"].isna()].copy()
    # history = everything played EXCEPT the 2026 WC matches handled separately,
    # but the 8 played WC26 results ARE part of history for rating purposes.
    history = played.copy()
    return history, wc26_played, wc26_sched


def reconstruct_groups(wc26: pd.DataFrame) -> dict:
    """Reconstruct {letter: [4 teams]} from WC2026 fixtures via connected components,
    assigning letters by the seeded anchor team and validating membership."""
    import networkx as nx

    G = nx.Graph()
    for _, r in wc26.iterrows():
        G.add_edge(r["home_team"], r["away_team"])
    comps = [set(c) for c in nx.connected_components(G)]
    if len(comps) != 12 or any(len(c) != 4 for c in comps):
        raise ValueError(f"Expected 12 groups of 4; got sizes {sorted(len(c) for c in comps)}")

    anchor_to_letter = {team: letter for letter, team in WC2026_ANCHORS.items()}
    groups = {}
    for comp in comps:
        anchors = [t for t in comp if t in anchor_to_letter]
        if len(anchors) != 1:
            raise ValueError(f"Group {sorted(comp)} has anchors {anchors}; expected exactly 1.")
        groups[anchor_to_letter[anchors[0]]] = sorted(comp)
    if set(groups) != set(WC2026_ANCHORS):
        raise ValueError(f"Missing group letters: {set(WC2026_ANCHORS) - set(groups)}")
    return dict(sorted(groups.items()))


def wc2026_bundle():
    """Convenience: everything the pipeline needs for the 2026 run."""
    df = load_results()
    history, played, sched = split_history(df)
    wc26_all = pd.concat([played, sched]).sort_values("date")
    groups = reconstruct_groups(wc26_all)
    return {
        "all": df,
        "history": history,
        "wc26_played": played,
        "wc26_scheduled": sched,
        "wc26_fixtures": wc26_all,
        "groups": groups,
        "shootouts": load_shootouts(),
    }


if __name__ == "__main__":
    b = wc2026_bundle()
    print(f"history matches: {len(b['history']):,}")
    print(f"WC2026 played: {len(b['wc26_played'])}, scheduled: {len(b['wc26_scheduled'])}")
    print(f"teams: {sum(len(v) for v in b['groups'].values())}")
    for g, teams in b["groups"].items():
        print(f"  Group {g}: {teams}")
