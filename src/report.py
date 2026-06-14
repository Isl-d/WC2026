"""Reporting: group standings, title odds, knockout bracket (text + figure)."""
from __future__ import annotations
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
ROUND_NAMES = {"R32": "Round of 32", "R16": "Round of 16", "QF": "Quarter-final",
               "SF": "Semi-final", "Final": "Final"}


def save_group_standings(sim_rows, groups, path=None):
    by_team = {r["team"]: r for r in sim_rows}
    records = []
    for g, teams in groups.items():
        rows = [by_team[t] for t in teams]
        rows.sort(key=lambda r: (-r["exp_pts"], -r["exp_gd"], -r["exp_gf"]))
        for rank, r in enumerate(rows, 1):
            records.append({
                "group": g, "rank": rank, "team": r["team"],
                "exp_pts": round(r["exp_pts"], 2),
                "exp_gf": round(r["exp_gf"], 2), "exp_ga": round(r["exp_ga"], 2),
                "exp_gd": round(r["exp_gd"], 2),
                "p_advance_%": round(r["R32"] * 100, 1),
            })
    df = pd.DataFrame(records)
    path = path or os.path.join(OUT, "group_standings.csv")
    df.to_csv(path, index=False)
    return df


def save_title_odds(sim_rows, path=None):
    df = pd.DataFrame([{
        "team": r["team"],
        "champion_%": round(r["Champion"] * 100, 2),
        "bronze_%": round(r["Bronze"] * 100, 2),
        "final_%": round(r["Final"] * 100, 2),
        "semi_%": round(r["SF"] * 100, 2),
        "quarter_%": round(r["QF"] * 100, 2),
        "r16_%": round(r["R16"] * 100, 2),
        "advance_%": round(r["R32"] * 100, 2),
    } for r in sim_rows])
    df = df.sort_values("champion_%", ascending=False).reset_index(drop=True)
    path = path or os.path.join(OUT, "title_odds.csv")
    df.to_csv(path, index=False)
    return df


def save_bracket_text(bracket, path=None):
    lines = ["WC2026 — most-likely bracket (favourite path)\n"]
    for rd in ("R32", "R16", "QF", "SF"):
        lines.append(f"\n== {ROUND_NAMES[rd]} ==")
        for (mid, a, b, w) in bracket[rd]:
            lines.append(f"  [{mid}] {a:<24} vs {b:<24} ->  {w}")
    mid, a, b, w = bracket["ThirdPlace"]
    lines.append("\n== Third-place play-off ==")
    lines.append(f"  [{mid}] {a:<24} vs {b:<24} ->  {w}")
    mid, a, b, w = bracket["Final"]
    lines.append(f"\n== {ROUND_NAMES['Final']} ==")
    lines.append(f"  [{mid}] {a:<24} vs {b:<24} ->  {w}")
    lines.append(f"\n*** PREDICTED CHAMPION: {bracket['Champion']} ***")
    lines.append(f"*** PREDICTED BRONZE:   {bracket['Bronze']} ***\n")
    text = "\n".join(lines)
    path = path or os.path.join(OUT, "bracket.txt")
    with open(path, "w") as f:
        f.write(text)
    return text


def save_bracket_figure(bracket, sim_rows, path=None):
    """Render R16 -> Final as a horizontal bracket."""
    champ_p = {r["team"]: r["Champion"] for r in sim_rows}
    rounds = ["R16", "QF", "SF", "Final"]
    # each round: list of (a,b,w)
    cols = {rd: [(a, b, w) for (_, a, b, w) in (bracket[rd] if rd != "Final"
            else [bracket["Final"]])] for rd in rounds}

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.axis("off")
    x_gap = 3.2
    n0 = len(cols["R16"])  # 8 matches
    slot_h = 1.0
    # positions per round
    for ci, rd in enumerate(rounds):
        matches = cols[rd]
        x = ci * x_gap
        total = n0
        step = total / len(matches)
        for mi, (a, b, w) in enumerate(matches):
            y = (mi + 0.5) * step
            ax.text(x, y + 0.18, f"{a}", ha="left", va="center", fontsize=9,
                    fontweight="bold" if w == a else "normal",
                    color="#0a7d2c" if w == a else "#555")
            ax.text(x, y - 0.18, f"{b}", ha="left", va="center", fontsize=9,
                    fontweight="bold" if w == b else "normal",
                    color="#0a7d2c" if w == b else "#555")
            ax.plot([x - 0.15, x - 0.15], [y - 0.4, y + 0.4], color="#bbb", lw=0.8)
        ax.text(x, n0 + 0.4, ROUND_NAMES[rd], ha="left", va="center",
                fontsize=11, fontweight="bold", color="#222")
    champ = bracket["Champion"]
    ax.text(len(rounds) * x_gap - 0.5, n0 / 2,
            f"CHAMPION\n{champ}\n{champ_p.get(champ,0)*100:.1f}% title prob",
            ha="left", va="center", fontsize=15, fontweight="bold", color="#b8860b")
    bronze = bracket.get("Bronze")
    if bronze:
        ax.text(len(rounds) * x_gap - 0.5, n0 / 2 - 1.1,
                f"3rd place: {bronze}", ha="left", va="center",
                fontsize=10, color="#8a6d3b")
    ax.set_xlim(-0.3, len(rounds) * x_gap + 3)
    ax.set_ylim(-0.5, n0 + 1)
    plt.title("FIFA World Cup 2026 — Predicted Knockout Bracket (favourite path)",
              fontsize=13, fontweight="bold")
    path = path or os.path.join(OUT, "bracket.png")
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path
