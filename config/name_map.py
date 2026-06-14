"""Country-name normalization.

results.csv is already fairly canonical, so this map mainly folds historical
predecessor names into their modern successors for Elo rating continuity, plus a
few spelling variants. Canonical forms are the strings used in the WC2026
fixtures inside results.csv (e.g. "Ivory Coast", "South Korea", "DR Congo",
"Czech Republic", "Curaçao", "United States", "Iran", "Turkey").
"""

# variant / historical  ->  canonical
NAME_MAP = {
    # historical predecessors (rating continuity)
    "West Germany": "Germany",
    "East Germany": "Germany",
    "Soviet Union": "Russia",
    "CIS": "Russia",
    "Czechoslovakia": "Czech Republic",
    "Czechia": "Czech Republic",
    "Yugoslavia": "Serbia",
    "FR Yugoslavia": "Serbia",
    "Serbia and Montenegro": "Serbia",
    "Zaïre": "DR Congo",
    "Zaire": "DR Congo",
    "Congo DR": "DR Congo",
    "DR Congo": "DR Congo",
    # spelling / alias variants -> dataset canonical
    "United States": "United States",
    "USA": "United States",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "Iran": "Iran",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
    "Curacao": "Curaçao",
    "Chinese Taipei": "Taiwan",
    "Brunei Darussalam": "Brunei",
    "Kyrgyz Republic": "Kyrgyzstan",
}


def canon(name: str) -> str:
    """Return the canonical team name."""
    if not isinstance(name, str):
        return name
    return NAME_MAP.get(name.strip(), name.strip())
