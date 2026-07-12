"""Real WC2026 knockout state as of 12 July 2026 (all quarter-finals done, semis set).

Group stage + R32 + R16 + all four quarter-finals are complete. The FINAL FOUR is set:
  Semi-final 1: FRANCE vs SPAIN   (14 Jul)
  Semi-final 2: ENGLAND vs ARGENTINA (15 Jul)
Neither semi has been played yet. The pipeline runs in KNOCKOUT MODE: it fixes every decided
match (KNOWN_RESULTS, keyed by official match id) and Monte-Carlo simulates the rest
(2 semis → 3rd place → Final).

Quarter-final results: France 2–0 Morocco, Spain 2–1 Belgium, England 2–1 Norway,
Argentina 3–1 Switzerland (a.e.t.). Notable earlier: Norway knocked out Brazil in the R16.

Sources: CBS / Yahoo / FIFA WC2026 coverage, 28 Jun – 12 Jul 2026.

Caveats: individual 15–27 June group scores were not reliably retrievable, so Elo/model
strength reflects results.csv (through 14 June) + current injuries, not the group run.
A few early-knockout exact scores (winner known, score not) are shown as the model's
most-likely scoreline but still flagged FT.
"""

AS_OF = "12 Jul 2026"

# Final group standings: group -> [1st, 2nd, 3rd, 4th] (points for known top 3).
GROUP_STANDINGS = {
    "A": [("Mexico", 9), ("South Africa", 4), ("South Korea", 3), ("Czech Republic", None)],
    "B": [("Switzerland", 7), ("Canada", 4), ("Bosnia and Herzegovina", 1), ("Qatar", None)],
    "C": [("Brazil", 7), ("Morocco", 7), ("Scotland", 3), ("Haiti", None)],
    "D": [("United States", 6), ("Australia", 4), ("Paraguay", 4), ("Turkey", None)],
    "E": [("Germany", 6), ("Ivory Coast", 6), ("Ecuador", 4), ("Curaçao", None)],
    "F": [("Netherlands", 7), ("Japan", 5), ("Sweden", 4), ("Tunisia", None)],
    "G": [("Belgium", 5), ("Egypt", 5), ("Iran", 3), ("New Zealand", None)],
    "H": [("Spain", 7), ("Cape Verde", 3), ("Uruguay", 2), ("Saudi Arabia", None)],
    "I": [("France", 9), ("Norway", 6), ("Senegal", 3), ("Iraq", None)],
    "J": [("Argentina", 9), ("Austria", 4), ("Algeria", 4), ("Jordan", None)],
    "K": [("Colombia", 7), ("Portugal", 5), ("DR Congo", 4), ("Uzbekistan", None)],
    "L": [("England", 7), ("Croatia", 6), ("Ghana", 4), ("Panama", None)],
}

# Real Round-of-32 bracket, keyed by official match id (matches config.tournaments).
R32_BRACKET = {
    73: ("South Africa", "Canada"),
    74: ("Germany", "Paraguay"),
    75: ("Netherlands", "Morocco"),
    76: ("Brazil", "Japan"),
    77: ("France", "Sweden"),
    78: ("Ivory Coast", "Norway"),
    79: ("Mexico", "Ecuador"),
    80: ("England", "DR Congo"),
    81: ("United States", "Algeria"),     # best-third opponent reconstructed
    82: ("Belgium", "Senegal"),           # best-third opponent reconstructed
    83: ("Portugal", "Croatia"),
    84: ("Spain", "Austria"),
    85: ("Switzerland", "Iran"),          # best-third opponent reconstructed
    86: ("Argentina", "Cape Verde"),
    87: ("Colombia", "Ghana"),            # best-third opponent reconstructed
    88: ("Australia", "Egypt"),
}

# Every decided match: mid -> (winner, (goalsA, goalsB) or None if only winner known).
# Orientation of the score matches the match's (teamA, teamB) as built from feeders.
KNOWN_RESULTS = {
    # Round of 32
    73: ("Canada", (0, 1)),
    74: ("Paraguay", (1, 1)),      # 3–4 pens
    75: ("Morocco", (1, 1)),       # 2–3 pens
    76: ("Brazil", (2, 1)),
    77: ("France", (3, 0)),
    78: ("Norway", None),          # Norway advanced; score unconfirmed
    79: ("Mexico", (2, 0)),
    80: ("England", None),
    81: ("United States", None),
    82: ("Belgium", None),
    83: ("Portugal", None),
    84: ("Spain", None),
    85: ("Switzerland", None),
    86: ("Argentina", None),
    87: ("Colombia", None),
    88: ("Egypt", None),
    # Round of 16
    89: ("France", (0, 1)),        # Paraguay 0–1 France (bracket order: Paraguay, France)
    90: ("Morocco", (0, 3)),       # Canada 0–3 Morocco
    91: ("Norway", (1, 2)),        # Brazil 1–2 Norway (upset)
    92: ("England", (2, 3)),       # Mexico 2–3 England
    93: ("Spain", (0, 1)),         # Portugal 0–1 Spain
    94: ("Belgium", (1, 4)),       # USA 1–4 Belgium
    95: ("Argentina", (3, 2)),     # Argentina 3–2 Egypt
    96: ("Switzerland", (1, 1)),   # Switzerland 1–1 Colombia (pens)
    # Quarter-finals (all 4 done)
    97: ("France", (2, 0)),        # France 2–0 Morocco
    98: ("England", (1, 2)),       # Norway 1–2 England
    99: ("Spain", (2, 1)),         # Spain 2–1 Belgium
    100: ("Argentina", (3, 1)),    # Argentina 3–1 Switzerland (a.e.t.)
    # Semi-finals (France–Spain, England–Argentina) not yet played → simulated
}
