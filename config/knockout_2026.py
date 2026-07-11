"""Real WC2026 knockout state as of 1 July 2026 (group stage complete, R32 underway).

The pipeline runs in KNOCKOUT MODE: it starts from the real Round-of-32 bracket, fixes
every match already decided (KNOWN_RESULTS, keyed by official match id), and Monte-Carlo
simulates the rest (remaining R32 → R16 → QF → SF → 3rd place → Final).

As of 1 July, 7 of the 16 R32 ties are decided (Canada, Paraguay, Morocco, Brazil, France,
Norway, Mexico have advanced).

Sources: CBS / Yahoo / FIFA WC2026 coverage, 28 Jun – 1 Jul 2026.

Caveats: individual 15–27 June group scores were not reliably retrievable, so Elo/model
strength reflects results.csv (through 14 June) + current injuries, not the group run.
The four "best third-placed" R32 matchups are a reconstruction (GD tiebreakers unverified).
"""

AS_OF = "1 Jul 2026"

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
    # 80–88 not yet final as of 1 Jul, and R16 onward not played → simulated
}
