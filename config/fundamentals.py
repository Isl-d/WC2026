"""Klement-style socioeconomic / environmental fundamentals per nation.

Inspired by Joachim Klement's World Cup model, which predicts from fundamentals
rather than match results:
  - population  -> available talent pool
  - GDP         -> wealth / resources  (we use GDP *per capita* so it measures
                   wealth intensity and does not just re-encode population)
  - climate     -> cooler climates favoured; proxied by |latitude| of the capital
                   (higher = cooler). Mean annual temperature is an alternative.
  - FIFA rank   -> current competitive standing (note: this is essentially a
                   weaker Elo, so expect heavy redundancy with our Elo feature).

Committed static snapshot (approx 2024-26) for reproducibility, same pattern as
config/squad_strength.py. Values feed z-scored covariates in the Dixon-Coles model
(src/ratings.build_features); relative ordering matters more than exact figures.
Keys are canonical results.csv names. Teams absent here fall back to neutral (z=0).

Tuple order: (population_millions, gdp_per_capita_usd, capital_abs_latitude, fifa_rank_points)
"""

FUNDAMENTALS = {
    # ---- 48 WC2026 teams ----
    "Mexico":                 (129.0, 13800, 19.4, 1640),
    "South Africa":           (60.0,   6700, 25.7, 1430),
    "South Korea":            (51.7,  35000, 37.5, 1570),
    "Czech Republic":         (10.7,  30500, 50.1, 1490),
    "Canada":                 (40.0,  54000, 45.4, 1500),
    "Bosnia and Herzegovina": (3.2,    8400, 43.9, 1430),
    "Qatar":                  (2.7,   80000, 25.3, 1450),
    "Switzerland":            (8.8,   99000, 46.9, 1640),
    "Brazil":                 (216.0, 11000, 15.8, 1760),
    "Haiti":                  (11.7,   1700, 18.5, 1280),
    "Morocco":                (37.0,   4000, 34.0, 1700),
    "Scotland":               (5.5,   49000, 55.9, 1500),
    "Australia":              (26.0,  65000, 35.3, 1530),
    "Paraguay":               (6.8,    6200, 25.3, 1480),
    "Turkey":                 (85.0,  13000, 39.9, 1560),
    "United States":          (335.0, 85000, 38.9, 1640),
    "Curaçao":                (0.15,  18000, 12.1, 1350),
    "Ecuador":                (18.0,   6500,  0.2, 1570),
    "Germany":                (84.0,  54000, 52.5, 1720),
    "Ivory Coast":            (28.0,   2700,  6.8, 1500),
    "Japan":                  (125.0, 33000, 35.7, 1650),
    "Netherlands":            (17.7,  64000, 52.4, 1750),
    "Sweden":                 (10.5,  56000, 59.3, 1530),
    "Tunisia":                (12.0,   3900, 36.8, 1500),
    "Belgium":                (11.7,  54000, 50.8, 1740),
    "Egypt":                  (111.0,  3500, 30.0, 1520),
    "Iran":                   (89.0,   4700, 35.7, 1620),
    "New Zealand":            (5.2,   48000, 41.3, 1330),
    "Cape Verde":             (0.6,    4300, 14.9, 1370),
    "Saudi Arabia":           (37.0,  33000, 24.7, 1420),
    "Spain":                  (48.0,  33000, 40.4, 1875),
    "Uruguay":                (3.4,   22000, 34.9, 1680),
    "France":                 (68.0,  46000, 48.9, 1860),
    "Iraq":                   (44.0,   5900, 33.3, 1380),
    "Norway":                 (5.5,   87000, 59.9, 1550),
    "Senegal":                (17.7,   1800, 14.7, 1630),
    "Algeria":                (45.0,   5400, 36.8, 1530),
    "Argentina":              (46.0,  13000, 34.6, 1865),
    "Austria":                (9.1,   56000, 48.2, 1580),
    "Jordan":                 (11.3,   4700, 31.9, 1390),
    "Colombia":               (52.0,   6900,  4.7, 1690),
    "DR Congo":               (102.0,   650,  4.3, 1450),
    "Portugal":               (10.3,  28000, 38.7, 1780),
    "Uzbekistan":             (35.0,   2500, 41.3, 1430),
    "Croatia":                (3.9,   20000, 45.8, 1700),
    "England":                (56.0,  49000, 51.5, 1820),
    "Ghana":                  (34.0,   2400,  5.6, 1450),
    "Panama":                 (4.4,   18000,  9.0, 1450),
    # ---- common additional training nations (for the 2016-26 fit window) ----
    "Italy":                  (59.0,  39000, 41.9, 1710),
    "Serbia":                 (6.6,   12000, 44.8, 1540),
    "Poland":                 (37.0,  22000, 52.2, 1540),
    "Denmark":                (5.9,   68000, 55.7, 1650),
    "Wales":                  (3.1,   49000, 51.5, 1560),
    "Nigeria":                (223.0,  2200,  9.1, 1500),
    "Cameroon":               (28.0,   1700,  3.9, 1480),
    "Peru":                   (34.0,   7000, 12.0, 1500),
    "Chile":                  (19.6,  17000, 33.4, 1530),
    "Russia":                 (144.0, 14000, 55.8, 1530),
    "Ukraine":                (38.0,   5500, 50.5, 1560),
    "Greece":                 (10.4,  22000, 38.0, 1480),
    "Romania":                (19.0,  18000, 44.4, 1490),
    "Hungary":                (9.6,   22000, 47.5, 1530),
    "Costa Rica":             (5.2,   17000,  9.9, 1480),
    "Venezuela":              (28.0,   3500, 10.5, 1480),
    "Slovakia":               (5.4,   24000, 48.1, 1480),
    "Slovenia":               (2.1,   33000, 46.1, 1500),
    "Mali":                   (22.0,    900, 12.6, 1480),
}


def _col(i):
    return {team: vals[i] for team, vals in FUNDAMENTALS.items()}


def population():     return _col(0)
def gdp_per_capita(): return _col(1)
def climate_lat():    return _col(2)
def fifa_rank_pts():  return _col(3)
