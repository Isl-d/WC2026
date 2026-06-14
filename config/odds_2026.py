"""Bookmaker outright-winner odds snapshot for WC2026 (benchmark only).

Source: ESPN championship odds table, ~June 14 2026 (American odds). Used ONLY to
benchmark/calibrate the model's title probabilities — never as a model input.
Teams not individually listed by the book were quoted 200/1+ ("longshots"); we
record them at a nominal +20000 so the implied-probability comparison is complete.
"""

# American odds
TITLE_ODDS_AMERICAN = {
    "Spain": 450,
    "France": 450,
    "England": 750,
    "Portugal": 800,
    "Argentina": 1000,
    "Brazil": 1100,
    "Germany": 1400,
    "Netherlands": 1600,
    "Norway": 3500,
    "Morocco": 3500,
    "Belgium": 4000,
    "United States": 4000,
    "Colombia": 5000,
    "Mexico": 5000,
    "Japan": 6000,
    "Uruguay": 6500,
    "Switzerland": 8000,
    "Ecuador": 8000,
    "Croatia": 9000,
    "Senegal": 9000,
    "Turkey": 11000,
    "Sweden": 12000,
    "Austria": 15000,
}

# Everyone else quoted as deep longshots.
_LONGSHOTS = [
    "South Korea", "Australia", "Scotland", "Canada", "Ivory Coast", "Egypt",
    "Ghana", "Bosnia and Herzegovina", "Algeria", "Paraguay", "Czech Republic",
    "Tunisia", "Iran", "DR Congo", "Saudi Arabia", "Panama", "Qatar",
    "Cape Verde", "Uzbekistan", "New Zealand", "Iraq", "South Africa", "Jordan",
    "Curaçao", "Haiti",
]
for _t in _LONGSHOTS:
    TITLE_ODDS_AMERICAN.setdefault(_t, 20000)
