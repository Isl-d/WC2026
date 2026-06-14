"""Curated squad-strength table for the 48 WC2026 teams.

Values are approximate total squad market value in EUR millions, mid-2026
(Transfermarkt-style ordering). Transfermarkt blocks automated fetching, so this
is a committed static snapshot for reproducibility. It is used only as a z-scored
prior blended with Elo (see src/ratings.py); relative ordering matters more than
the exact figures, and the blend weight is tuned on a recent-match holdout.

Keys use the canonical names from results.csv (config.name_map.canon).
"""

SQUAD_VALUE_EUR_M = {
    # top tier
    "England": 1400,
    "France": 1350,
    "Spain": 1250,
    "Brazil": 1050,
    "Portugal": 1000,
    "Germany": 950,
    "Netherlands": 850,
    "Argentina": 750,
    "Belgium": 540,
    "Norway": 520,
    # strong
    "Uruguay": 460,
    "Turkey": 450,
    "Croatia": 360,
    "Morocco": 410,
    "Colombia": 400,
    "Sweden": 380,
    "Ecuador": 360,
    "Senegal": 360,
    "Austria": 350,
    "United States": 350,
    "Japan": 330,
    "Switzerland": 320,
    "Algeria": 280,
    # mid
    "South Korea": 260,
    "Ivory Coast": 260,
    "Czech Republic": 250,
    "Ghana": 250,
    "Bosnia and Herzegovina": 210,
    "Mexico": 230,
    "Canada": 220,
    "Scotland": 200,
    "Egypt": 200,
    "DR Congo": 180,
    # lower
    "Iran": 140,
    "Australia": 130,
    "Tunisia": 120,
    "Paraguay": 120,
    "Saudi Arabia": 95,
    "Cape Verde": 90,
    "South Africa": 90,
    "Curaçao": 75,
    "Qatar": 70,
    "Uzbekistan": 70,
    "Haiti": 70,
    "New Zealand": 60,
    "Iraq": 60,
    "Panama": 60,
    "Jordan": 45,
}

# A broader table used when backtesting older tournaments (period-appropriate
# values would be ideal; for teams absent here the blend falls back to Elo-only).
SQUAD_VALUE_EXTRA = {
    "Italy": 700, "Poland": 350, "Serbia": 350, "Denmark": 380, "Wales": 250,
    "Russia": 200, "Nigeria": 300, "Cameroon": 220, "Peru": 150, "Chile": 180,
    "Costa Rica": 90, "Ukraine": 260, "Greece": 200, "Romania": 200,
}


def all_values() -> dict:
    v = dict(SQUAD_VALUE_EXTRA)
    v.update(SQUAD_VALUE_EUR_M)  # 2026 table wins on overlap
    return v
