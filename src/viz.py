"""Stage-by-stage prediction images with flags and scores (for the README).

Produces:
  outputs/viz/group_stage.png            — 12 group cards: predicted table + fixtures
  outputs/viz/knockout_round_of_32.png   — match cards with flags + predicted scores
  outputs/viz/knockout_round_of_16.png
  outputs/viz/knockout_quarter-finals.png
  outputs/viz/knockout_semi-finals.png
  outputs/viz/knockout_final.png         — final + third-place play-off
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import FancyBboxPatch

from src.flags import flag_image, ensure_flags
from config.tournaments import HOSTS_2026

VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs", "viz")
GREEN = "#0a7d2c"
AMBER = "#c9921f"
INK = "#1c1c1c"
GREY = "#8a8a8a"
CARD = "#f6f6f4"
LINE = "#dddddd"
STAMP = ""  # set by run via set_stamp(); e.g. "data through 14 Jun 2026 · 250k sims"


def set_stamp(text):
    global STAMP
    STAMP = text


def _stamp(fig):
    if STAMP:
        fig.text(0.5, 0.004, STAMP, ha="center", va="bottom", fontsize=8,
                 color=GREY, style="italic")


# ---- score helpers ---------------------------------------------------------
def _setting(a, b):
    """(home, away, neutral) with host advantage, mirroring simulate._setting."""
    ha, hb = a in HOSTS_2026, b in HOSTS_2026
    if ha and not hb:
        return a, b, False
    if hb and not ha:
        return b, a, False
    return a, b, True


def predicted_score(model, a, b):
    """Most-likely scoreline for fixture a vs b, returned in (a, b) order."""
    home, away, neutral = _setting(a, b)
    M = model.score_matrix(home, away, neutral)
    i, j = np.unravel_index(np.argmax(M), M.shape)  # home goals, away goals
    return (i, j) if home == a else (j, i)


def decisive_score(model, winner, loser):
    """Most-likely *decisive* scoreline (winner wins), in (winner, loser) order."""
    home, away, neutral = _setting(winner, loser)
    M = model.score_matrix(home, away, neutral)
    if home == winner:
        mask = np.tril(np.ones_like(M), -1)   # home > away
    else:
        mask = np.triu(np.ones_like(M), 1)    # away > home
    Mm = M * mask
    i, j = np.unravel_index(np.argmax(Mm), M.shape)
    gw, gl = (i, j) if home == winner else (j, i)
    return gw, gl


# ---- drawing primitives ----------------------------------------------------
def _flag(ax, team, x, y, zoom=0.30):
    img = flag_image(team)
    if img is None:
        return
    ab = AnnotationBbox(OffsetImage(img, zoom=zoom), (x, y), frameon=True,
                        box_alignment=(0.5, 0.5), pad=0.1,
                        bboxprops=dict(edgecolor=LINE, linewidth=0.5))
    ax.add_artist(ab)


def _card(ax, x, y, w, h, fc=CARD):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=LINE, lw=1.0, mutation_aspect=1))


# ---- group stage -----------------------------------------------------------
def _fixed_results(played):
    fixed = {}
    for r in played.itertuples(index=False):
        fixed[(r.home_team, r.away_team)] = (int(r.home_score), int(r.away_score))
    return fixed


def _draw_group_card(ax, g, teams, by_team, fixed, model):
    ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
    rows = sorted([by_team[t] for t in teams],
                  key=lambda r: (-r["exp_pts"], -r["exp_gd"], -r["exp_gf"]))
    ax.text(0.15, 11.5, f"Group {g}", fontsize=16, fontweight="bold", color=INK)
    ax.text(6.7, 11.55, "Pts", fontsize=9, color=GREY, ha="center")
    ax.text(7.9, 11.55, "GD", fontsize=9, color=GREY, ha="center")
    ax.text(9.2, 11.55, "Q%", fontsize=9, color=GREY, ha="center")
    y = 10.6
    for rank, r in enumerate(rows):
        color = GREEN if rank < 2 else (AMBER if rank == 2 else GREY)
        _flag(ax, r["team"], 0.55, y, zoom=0.30)
        ax.text(1.15, y, r["team"], fontsize=12, va="center", color=INK,
                fontweight="bold" if rank < 2 else "normal")
        ax.text(6.7, y, f"{r['exp_pts']:.1f}", fontsize=11, va="center", ha="center", color=INK)
        ax.text(7.9, y, f"{r['exp_gd']:+.1f}", fontsize=11, va="center", ha="center", color=INK)
        ax.text(9.2, y, f"{r['R32']*100:.0f}", fontsize=11, va="center", ha="center",
                color=color, fontweight="bold")
        y -= 0.82
    # fixtures
    ax.plot([0.2, 9.8], [6.7, 6.7], color=LINE, lw=1.0)
    ax.text(0.2, 6.15, "Fixtures  (FT = played · else predicted)", fontsize=9, color=GREY)
    fy = 5.4
    for i in range(4):
        for j in range(i + 1, 4):
            ta, tb = teams[i], teams[j]
            if (ta, tb) in fixed:
                (ga, gb), tag = fixed[(ta, tb)], "FT"
            elif (tb, ta) in fixed:
                gb2, ga2 = fixed[(tb, ta)]; ga, gb, tag = ga2, gb2, "FT"
            else:
                ga, gb = predicted_score(model, ta, tb); tag = "pred"
            sc_color = INK if tag == "FT" else GREY
            _flag(ax, ta, 0.55, fy, zoom=0.20)
            ax.text(1.05, fy, ta[:13], fontsize=10, va="center", ha="left", color=INK)
            ax.text(5.0, fy, f"{ga} – {gb}", fontsize=11, va="center", ha="center",
                    fontweight="bold", color=sc_color)
            ax.text(4.0, fy, tag, fontsize=6.5, va="center", ha="right",
                    color=GREEN if tag == "FT" else GREY)
            ax.text(8.95, fy, tb[:13], fontsize=10, va="center", ha="right", color=INK)
            _flag(ax, tb, 9.45, fy, zoom=0.20)
            fy -= 0.85


def render_group_page(letters, groups, played, by_team, model, title, path):
    fixed = _fixed_results(played)
    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    fig.suptitle(title, fontsize=21, fontweight="bold", y=0.997)
    for idx, ax in enumerate(axes.ravel()):
        if idx >= len(letters):
            ax.axis("off"); continue
        g = letters[idx]
        _draw_group_card(ax, g, groups[g], by_team, fixed, model)
    plt.tight_layout(rect=[0, 0.02, 1, 0.985])
    _stamp(fig)
    os.makedirs(VIZ_DIR, exist_ok=True)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()
    return path


def render_group_stage(model, groups, played, sim_rows):
    """Two readable pages: groups A–F and G–L."""
    by_team = {r["team"]: r for r in sim_rows}
    letters = list(groups.keys())
    p1 = render_group_page(letters[:6], groups, played, by_team, model,
                           "FIFA World Cup 2026 — Predicted Group Stage (A–F)",
                           os.path.join(VIZ_DIR, "group_stage_1.png"))
    p2 = render_group_page(letters[6:], groups, played, by_team, model,
                           "FIFA World Cup 2026 — Predicted Group Stage (G–L)",
                           os.path.join(VIZ_DIR, "group_stage_2.png"))
    return [p1, p2]


# ---- knockout stages -------------------------------------------------------
def _match_card(ax, x, y, w, team_a, team_b, ga, gb, winner, mid=None, tag=None):
    h = 1.0
    _card(ax, x, y, w, h)
    cy_a, cy_b = y + 0.68, y + 0.30
    for team, cy, gl in ((team_a, cy_a, ga), (team_b, cy_b, gb)):
        win = team == winner
        _flag(ax, team, x + 0.32, cy, zoom=0.22)
        ax.text(x + 0.62, cy, team[:18], fontsize=10, va="center",
                color=GREEN if win else INK, fontweight="bold" if win else "normal")
        ax.text(x + w - 0.25, cy, str(gl), fontsize=11, va="center", ha="right",
                color=GREEN if win else INK, fontweight="bold" if win else "normal")
    if mid:
        ax.text(x + 0.06, y + 0.5, f"{mid}", fontsize=6, va="center", ha="left",
                color=GREY, rotation=90)
    if tag:
        ax.text(x + w - 0.25, y + 0.06, tag, fontsize=6.5, va="center", ha="right",
                color=GREEN if tag == "FT" else GREY)


def render_knockout_round(round_name, matches, model, path=None):
    """matches: list of (mid, team_a, team_b, winner). Predicted scores computed here."""
    n = len(matches)
    ncol = 2 if n > 4 else 1
    nrow = int(np.ceil(n / ncol))
    fig_h = max(2.2, nrow * 1.25 + 1.0)
    fig_w = 7.2 * ncol
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, ncol * 7.0); ax.set_ylim(0, nrow * 1.25 + 0.6)
    ax.axis("off")
    ax.text(0.1, nrow * 1.25 + 0.25, f"FIFA World Cup 2026 — {round_name}",
            fontsize=15, fontweight="bold", color=INK)
    cw = 6.4
    for k, m in enumerate(matches):
        mid, a, b, w = m[0], m[1], m[2], m[3]
        real = m[4] if len(m) > 4 else None
        fixed = m[5] if len(m) > 5 else False
        col = k % ncol
        row = k // ncol
        x = col * 7.0 + 0.2
        y = (nrow - 1 - row) * 1.25 + 0.1
        if real is not None:
            ga, gb = real
        else:
            gw, gl = decisive_score(model, w, a if w != a else b)
            ga, gb = (gw, gl) if w == a else (gl, gw)
        tag = "FT" if fixed else "pred"
        _match_card(ax, x, y, cw, a, b, ga, gb, w, mid=mid, tag=tag)
    plt.tight_layout()
    _stamp(fig)
    fname = "knockout_" + round_name.lower().replace(" ", "_").replace("/", "-") + ".png"
    path = path or os.path.join(VIZ_DIR, fname)
    os.makedirs(VIZ_DIR, exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


def render_final_groups(standings, qualified_thirds, path=None):
    """Real final group standings (12 cards). standings: {G: [(team, pts|None), ...]}.
    Top 2 green (advanced), qualified best-thirds amber, others grey."""
    qthirds = set(qualified_thirds)
    letters = list(standings.keys())
    fig, axes = plt.subplots(4, 3, figsize=(15, 15))
    fig.suptitle("FIFA World Cup 2026 — Final Group Standings", fontsize=19,
                 fontweight="bold", y=0.997)
    for idx, ax in enumerate(axes.ravel()):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
        if idx >= len(letters):
            continue
        g = letters[idx]
        ax.text(0.15, 9.4, f"Group {g}", fontsize=14, fontweight="bold", color=INK)
        ax.text(9.2, 9.45, "Pts", fontsize=9, color=GREY, ha="center")
        y = 8.4
        for rank, (team, pts) in enumerate(standings[g]):
            advanced = rank < 2
            best_third = rank == 2 and team in qthirds
            color = GREEN if advanced else (AMBER if best_third else GREY)
            _flag(ax, team, 0.55, y, zoom=0.30)
            label = team + ("  ✓" if (advanced or best_third) else "")
            ax.text(1.2, y, label, fontsize=11.5, va="center", color=color,
                    fontweight="bold" if (advanced or best_third) else "normal")
            ax.text(9.2, y, "-" if pts is None else str(pts), fontsize=11,
                    va="center", ha="center", color=INK)
            y -= 1.05
    plt.tight_layout(rect=[0, 0.02, 1, 0.985])
    _stamp(fig)
    path = path or os.path.join(VIZ_DIR, "group_stage_final.png")
    os.makedirs(VIZ_DIR, exist_ok=True)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()
    return path


def render_title_odds(sim_rows, path=None, top=16):
    """Horizontal bar chart of title probability with flags — the headline visual."""
    rows = sorted(sim_rows, key=lambda r: -r["Champion"])[:top]
    teams = [r["team"] for r in rows]
    pct = [r["Champion"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.2))
    y = list(range(len(rows)))[::-1]  # highest at top
    maxp = max(pct)
    for yi, t, p in zip(y, teams, pct):
        ax.barh(yi, p, height=0.62, color=GREEN if p == maxp else "#3f7d57",
                alpha=0.92 if p == maxp else 0.65, zorder=2)
        _flag(ax, t, -maxp * 0.085, yi, zoom=0.22)
        ax.text(-maxp * 0.060, yi, t, ha="left", va="center", fontsize=11,
                color=INK, fontweight="bold" if p == maxp else "normal")
        ax.text(p + maxp * 0.012, yi, f"{p:.1f}%", ha="left", va="center",
                fontsize=10.5, color=INK, fontweight="bold" if p == maxp else "normal")
    ax.set_xlim(-maxp * 0.10, maxp * 1.15)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.axis("off")
    ax.set_title("FIFA World Cup 2026 — Title probability (% to win)",
                 fontsize=15, fontweight="bold", loc="left", color=INK, pad=14)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    _stamp(fig)
    path = path or os.path.join(VIZ_DIR, "title_odds.png")
    os.makedirs(VIZ_DIR, exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path


def render_all_knockouts(bracket, model):
    """Render one image per knockout stage from the deterministic bracket."""
    paths = {}
    stage_keys = [("Round of 32", "R32"), ("Round of 16", "R16"),
                  ("Quarter-finals", "QF"), ("Semi-finals", "SF")]
    for label, key in stage_keys:
        paths[label] = render_knockout_round(label, bracket[key], model)
    # final + third place as one image
    tp = bracket["ThirdPlace"]; fn = bracket["Final"]
    paths["Final"] = render_knockout_round("Final", [fn], model)
    paths["Third place"] = render_knockout_round("Third-place play-off", [tp], model)
    return paths
