"""Tournament format specs and bracket templates.

WC2026: 12 groups (A-L) of 4; top 2 + 8 best third-placed -> Round of 32.
The official R32 slot template (FIFA, drawn Dec 2025) is encoded below. Group
letters are assigned by the unique seeded "anchor" team in each group; the actual
4-team membership is reconstructed from the fixture data and validated against
these anchors in src/load.py.
"""

# --- WC2026 group letter <- seeded anchor team -------------------------------
WC2026_ANCHORS = {
    "A": "Mexico",
    "B": "Canada",
    "C": "Brazil",
    "D": "United States",
    "E": "Germany",
    "F": "Netherlands",
    "G": "Belgium",
    "H": "Spain",
    "I": "France",
    "J": "Argentina",
    "K": "Portugal",
    "L": "England",
}

# Hosts get home advantage in the simulator (all other WC matches are neutral).
HOSTS_2026 = {"United States", "Canada", "Mexico"}

# --- Round of 32 template ----------------------------------------------------
# Each slot is one of:
#   ("W", "A")            -> winner of group A
#   ("R", "A")            -> runner-up of group A
#   ("T", ("A","B",...))  -> a best-third-placed team eligible from these groups
# Match ids match the official schedule (73-88).
R32 = {
    73: (("R", "A"), ("R", "B")),
    74: (("W", "E"), ("T", ("A", "B", "C", "D", "F"))),
    75: (("W", "F"), ("R", "C")),
    76: (("W", "C"), ("R", "F")),
    77: (("W", "I"), ("T", ("C", "D", "F", "G", "H"))),
    78: (("R", "E"), ("R", "I")),
    79: (("W", "A"), ("T", ("C", "E", "F", "H", "I"))),
    80: (("W", "L"), ("T", ("E", "H", "I", "J", "K"))),
    81: (("W", "D"), ("T", ("B", "E", "F", "I", "J"))),
    82: (("W", "G"), ("T", ("A", "E", "H", "I", "J"))),
    83: (("R", "K"), ("R", "L")),
    84: (("W", "H"), ("R", "J")),
    85: (("W", "B"), ("T", ("E", "F", "G", "I", "J"))),
    86: (("W", "J"), ("R", "H")),
    87: (("W", "K"), ("T", ("D", "E", "I", "J", "L"))),
    88: (("R", "D"), ("R", "G")),
}

# Round of 16 (89-96): winners of the listed R32 matches.
R16 = {
    89: (74, 77),
    90: (73, 75),
    91: (76, 78),
    92: (79, 80),
    93: (83, 84),
    94: (81, 82),
    95: (86, 88),
    96: (85, 87),
}

# Quarterfinals (97-100): standard adjacent pairing of R16 winners.
QF = {
    97: (89, 90),
    98: (91, 92),
    99: (93, 94),
    100: (95, 96),
}

# Semifinals (101-102), third-place play-off (103), Final (104).
# Real 2026 bracket: QF1 (m97, France side) meets QF3 (m99, Spain side) in one semi, and
# QF2 (m98) meets QF4 (m100) in the other — confirmed by the actual France–Spain semifinal.
SF = {101: (97, 99), 102: (98, 100)}
# Third place: contested by the LOSERS of SF matches 101 & 102.
THIRD_PLACE = {103: (101, 102)}
FINAL = {104: (101, 102)}

# The 8 best-third slots and their eligible group-sets (for bipartite assignment).
THIRD_SLOTS = {mid: slot[1] for mid, slot in
               ((m, s) for m, pair in R32.items() for s in pair if s[0] == "T")}

# --- Backtest tournament specs (32-team format: 8 groups of 4, top 2 -> R16) --
# For backtesting we only need group membership + a simple seeded bracket; the
# loader reconstructs groups from each tournament's fixtures, and the simulator
# uses STD32_R16 to pair group winners/runners-up.
STD32_R16 = {
    # match: (("W"|"R", group), ("W"|"R", group))
    49: (("W", "A"), ("R", "B")),
    50: (("W", "C"), ("R", "D")),
    51: (("W", "E"), ("R", "F")),
    52: (("W", "G"), ("R", "H")),
    53: (("W", "B"), ("R", "A")),
    54: (("W", "D"), ("R", "C")),
    55: (("W", "F"), ("R", "E")),
    56: (("W", "H"), ("R", "G")),
}
STD32_QF = {57: (49, 50), 58: (53, 54), 59: (51, 52), 60: (55, 56)}
STD32_SF = {61: (57, 58), 62: (59, 60)}
STD32_FINAL = {63: (61, 62)}


def implied_prob_from_american(odds: int) -> float:
    """Convert American odds to implied probability (with vig)."""
    if odds < 0:
        return -odds / (-odds + 100.0)
    return 100.0 / (odds + 100.0)
