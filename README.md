# WC2026 Winner Prediction

Predicts the FIFA World Cup 2026 from 49k+ historical international results using a
**Dixon–Coles bivariate-Poisson goals model blended with Elo**, Monte-Carlo
simulated over the real tournament bracket. Produces group standings (points + goals),
the full knockout bracket, and each team's title probability — validated by
backtesting WC2018 & WC2022.

## The 2026 format (new)
2026 is the first 48-team World Cup, so the structure is unlike any previous edition:
- **48 teams → 12 groups (A–L) of 4.** Each team plays 3 group games (72 group matches).
- **Top 2 of each group (24) + the 8 best third-placed teams = 32** advance.
- That produces a brand-new **Round of 32** (no prior World Cup had one), then R16 → QF →
  SF → third-place play-off → Final. **104 matches** in total.

The pipeline implements this exactly, including the official R32 slot template and the
best-third bipartite assignment, and reports a **bronze-medal** probability alongside the title.

## Predicted tournament — stage by stage

> **Updated 10 July 2026 — knockout mode, quarter-finals.** The group stage, Round of 32 and
> Round of 16 are complete, and **1 of 4 quarter-finals is done** (France 2–0 Morocco). The
> forecast fixes every decided match (25 of them) and Monte-Carlo simulates the rest — the three
> remaining QFs, the semis, third-place and Final — over **250,000** simulations. Cards marked
> **FT** are real results (a few winner-known-score-unknown ties show the model's likely score);
> **pred** cards are simulated.
>
> **Seven teams remain:** France (already in the semis), Norway, England, Spain, Belgium,
> Argentina, Switzerland. Biggest R16 shock: **Norway knocked out Brazil 2–1**.
> Run it with `python run_knockout.py --sims 250000`.

### Title probability
![Title probability](outputs/viz/title_odds.png)

> Headline forecast among the seven survivors:
> 🇫🇷 **France 24.2%** · 🇦🇷 Argentina 23.3% · 🇪🇸 Spain 22.3% · 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England 17.3% ·
> 🇧🇪 Belgium 6.3% · 🇳🇴 Norway 3.6% · 🇨🇭 Switzerland 3.0%.
> France leads because it is the only side **already through to the semi-finals**. The bracket
> images below trace the single **most-likely path** (which ends with Spain); because no one path
> is likely, the path champion can differ from the probability leader — trust the chart for
> "who's most likely to win". Full distribution in [`outputs/title_odds.csv`](outputs/title_odds.csv).

### Final group standings
![Final group standings](outputs/viz/group_stage_final.png)

### Round of 32 (complete)
![Round of 32](outputs/viz/knockout_round_of_32.png)

### Round of 16 (complete)
![Round of 16](outputs/viz/knockout_round_of_16.png)

### Quarter-finals (1 of 4 played)
![Quarter-finals](outputs/viz/knockout_quarter-finals.png)

### Semi-finals
![Semi-finals](outputs/viz/knockout_semi-finals.png)

### Third-place play-off & Final
![Third-place play-off](outputs/viz/knockout_third-place_play-off.png)
![Final](outputs/viz/knockout_final.png)

> **Caveats (10 July update):** the four "best third-placed" R32 matchups (USA / Belgium /
> Switzerland / Colombia opponents) depend on goal-difference tiebreakers I couldn't fully verify,
> so those pairings are a reconstruction (all four of those teams are now eliminated, so it does
> not affect the live forecast). The 15–27 June group scores weren't reliably retrievable, so team
> strength (Elo) reflects data **through 14 June** plus current injuries — not the group-stage run.

## Why a goals model (not a W/D/L classifier)
A classifier predicts who wins a match but **cannot produce goals, points, or
goal-difference tiebreakers**. Dixon–Coles models each match as a correlated pair of
Poisson goal counts, so it yields real scorelines → group points, GF/GA/GD, and
knockout outcomes. It is also validated before use.

## Quick start
```bash
pip install pandas numpy scipy scikit-learn xgboost matplotlib networkx
# data/results.csv, data/shootouts.csv, data/goalscorers.csv already present
python run.py --sims 250000         # group-stage live mode -> outputs/
python run_knockout.py --sims 250000  # KNOCKOUT MODE (group stage complete) -> outputs/
python run.py --quick               # fast smoke run (3k sims, no figure)
python run.py --backtest            # validation + decay tuning only
```

## How it works (pipeline)
1. **load.py** — ingest results/shootouts, normalize country names, split played
   history from WC2026 fixtures (12 played through 14 June, 60 scheduled), reconstruct the 12 groups
   from fixture pairings and validate against the official seeded anchors.
2. **elo.py** — chronological World-Football-Elo (tournament-weighted K, margin-of-
   victory multiplier, home advantage).
3. **ratings.py** — `build_features()` assembles per-team z-scored covariates: Elo
   (always), and optionally squad value + Klement fundamentals (population, GDP per
   capita, climate, FIFA ranking). Select with `--features` (see below).
4. **dixon_coles.py** — penalized-MLE bivariate Poisson with time decay, low-score
   correction, home term, and a fitted coefficient per covariate. `score_matrix()`
   gives the full scoreline distribution for any fixture.
5. **simulate.py** — live-mode Monte Carlo: fix the 12 played results, sample the 60
   remaining group games, apply FIFA tiebreakers, advance top-2 + 8 best thirds
   (assigned to R32 slots by bipartite matching), play out R32→Final with
   shootout-resolved draws. Hosts (USA/MEX/CAN) get home advantage.
6. **availability.py** — current injuries/suspensions → per-team Elo penalty (see below).
7. **backtest.py** — retro-predict WC2018/2022 with no leakage; RPS/Brier/log-loss vs
   Elo-only and uniform baselines; tunes the decay `xi`.
8. **report.py / benchmark_odds.py / viz.py** — write CSVs + bracket figure + the
   stage-by-stage flag/score images, and compare title probabilities against a bookmaker
   odds snapshot (sanity check, not a model input).

## Validation (backtest)
| | RPS (lower better) |
|---|---|
| **Model** | **0.206** |
| Elo-only baseline | 0.212 |
| Uniform baseline | 0.241 |

The model beats both baselines on WC2018 and WC2022. Best decay `xi=0.0006`
(~3-year half-life). It also correlates with the live bookmaker market at
Pearson ≈ 0.88 / Spearman ≈ 0.80.

## Do extra variables help? (measured, not assumed)
Squad value and the Klement fundamentals (population, GDP, climate, FIFA ranking) were
each added as covariates and scored **out-of-sample** on a 1,099-match recent holdout
(`python -m src.backtest --features`):

| feature set | OOS RPS |
|---|---|
| elo | 0.1595 |
| elo+squad | 0.1595 |
| elo+klement | 0.1596 |
| elo + each fundamental individually | 0.1596 |
| elo+squad+klement | 0.1593 |

**They don't help.** Every fundamental added to Elo leaves accuracy unchanged or slightly
worse, with near-zero fitted coefficients; FIFA ranking is the most redundant (it *is* a
ranking, so it just re-encodes Elo). This is expected: with 49k match results distilled
into Elo, the distal socioeconomic variables that Klement's results-free model relied on
carry no extra signal. The full combo's 0.0002 RPS "edge" is noise (collinearity seesaw
in the betas). Default stays `elo+squad`; the others remain available via `--features`
for inspection.

## The one thing that *does* move the needle: injuries/availability
Statistical fundamentals are redundant with Elo, but **current absences are information Elo
cannot have**. `config/availability.py` holds a transparent, editable list of injured/suspended
players per team (tagged star/key/squad), converted to an Elo-point penalty and applied to the
2026 teams before simulating. Current snapshot (June 2026) hits Brazil hardest (−45: Rodrygo,
Estêvão, Militão) and the Netherlands (−39: de Ligt, Simons, Timber), nudging their title odds
down. Toggle with `--no-injuries`. Honest caveat: there is no historical injury dataset to
backtest this against, so it is an **expert-adjustment layer**, not a validated statistical
feature — but it is the lever that actually changes predictions.

## Outputs (`outputs/`)
- `group_standings.csv` — per team: expected points, GF, GA, GD, P(advance).
- `title_odds.csv` — P(champion / bronze / final / semi / quarter / R16 / advance), ranked.
- `bracket.txt` + `bracket.png` — most-likely (favourite-path) knockout bracket.
- `viz/*.png` — the stage-by-stage images above (title-odds chart, group cards, knockout
  rounds; flags + scores), date-stamped and regenerated each run.

## Tuning knobs
- `--xi` time decay (default 0.0006, tuned on the WC2018/2022 backtest).
- `--features` covariate set: `elo`, `elo+squad` (default), `elo+klement`,
  `elo+squad+klement`, `all`. All measured near-equivalent OOS (see above) — Elo carries
  the signal; the rest are available but redundant.
- `--no-injuries` ignore the current availability adjustments.
- `--sims` Monte-Carlo runs (default 250000). `--seed` reproducibility.
- `config/squad_strength.py`, `config/fundamentals.py`, `config/availability.py`,
  `config/odds_2026.py` are point-in-time snapshots — edit to refresh priors / injuries /
  market benchmark.

## Notes
- Tournament is **live**: predictions are conditioned on the **12 group matches played
  through 14 June 2026**. The 15 June fixtures had not finished at the time of this update,
  so they remain unplayed in the data. Re-running after more results updates the forecast.
- Squad-strength values are an approximate committed snapshot (Transfermarkt blocks
  automated fetching); they feed a z-scored prior, so relative ordering is what matters.
