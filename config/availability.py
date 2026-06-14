"""Current squad availability — injuries / suspensions for WC2026 (the one lever Elo
cannot know).

Each absent player is tagged by importance; the per-team Elo penalty is the sum of the
tier weights below. This is applied as an additive adjustment to a team's current Elo for
the 2026 prediction only (not for the historical fit / backtest).

Honest caveat: there is no historical injury dataset to backtest this against, so this is
an **expert-adjustment layer**, not a statistically validated feature. It is deliberately
transparent and easy to edit — update `ABSENCES` as squads/news change and re-run.

Sources: ESPN / SI / Flashscore WC2026 injury trackers, ~June 2026.
"""

# Elo-point penalty by player importance (a ~45-pt swing ≈ a meaningful odds shift).
TIER_PENALTY = {"star": 18.0, "key": 9.0, "squad": 3.0}

# team -> list of (player, tier)
ABSENCES = {
    "Brazil":      [("Rodrygo", "star"), ("Estêvão", "star"), ("Éder Militão", "key")],
    "Netherlands": [("Matthijs de Ligt", "star"), ("Xavi Simons", "key"),
                    ("Jurriën Timber", "key"), ("Jerdy Schouten", "squad")],
    "Japan":       [("Kaoru Mitoma", "star"), ("Takumi Minamino", "key")],
    "Germany":     [("Marc-André ter Stegen", "key"), ("Serge Gnabry", "key"),
                    ("Lennart Karl", "squad")],
    "Argentina":   [("Juan Foyth", "key"), ("Valentín Carboni", "squad"),
                    ("Joaquín Panichelli", "squad")],
    "United States": [("Johnny Cardoso", "key"), ("Patrick Agyemang", "squad")],
    "Spain":       [("Fermín López", "key")],
    "France":      [("Hugo Ekitiké", "squad")],
    "Australia":   [("Lewis Miller", "key")],
    "Canada":      [("Marcelo Flores", "key")],
    "Scotland":    [("Billy Gilmour", "key")],
    "Austria":     [("Christoph Baumgartner", "key")],
}


def elo_adjustments() -> dict:
    """team -> negative Elo adjustment (0 if no notable absences)."""
    out = {}
    for team, players in ABSENCES.items():
        out[team] = -sum(TIER_PENALTY[tier] for _, tier in players)
    return out


def summary() -> list:
    """Sorted (team, penalty, [players]) for reporting."""
    adj = elo_adjustments()
    rows = [(t, adj[t], [p for p, _ in ABSENCES[t]]) for t in ABSENCES]
    return sorted(rows, key=lambda r: r[1])  # most-penalised first


if __name__ == "__main__":
    for team, pen, players in summary():
        print(f"  {team:<16} {pen:+6.0f}  ({', '.join(players)})")
