"""Flag images for the 48 WC2026 teams (downloaded once from flagcdn.com, cached)."""
from __future__ import annotations
import os
import urllib.request
import matplotlib.image as mpimg

FLAG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "flags")

# canonical team name -> ISO 3166-1 alpha-2 (flagcdn code; gb-* for home nations)
ISO = {
    "Mexico": "mx", "South Africa": "za", "South Korea": "kr", "Czech Republic": "cz",
    "Canada": "ca", "Bosnia and Herzegovina": "ba", "Qatar": "qa", "Switzerland": "ch",
    "Brazil": "br", "Haiti": "ht", "Morocco": "ma", "Scotland": "gb-sct",
    "Australia": "au", "Paraguay": "py", "Turkey": "tr", "United States": "us",
    "Curaçao": "cw", "Ecuador": "ec", "Germany": "de", "Ivory Coast": "ci",
    "Japan": "jp", "Netherlands": "nl", "Sweden": "se", "Tunisia": "tn",
    "Belgium": "be", "Egypt": "eg", "Iran": "ir", "New Zealand": "nz",
    "Cape Verde": "cv", "Saudi Arabia": "sa", "Spain": "es", "Uruguay": "uy",
    "France": "fr", "Iraq": "iq", "Norway": "no", "Senegal": "sn",
    "Algeria": "dz", "Argentina": "ar", "Austria": "at", "Jordan": "jo",
    "Colombia": "co", "DR Congo": "cd", "Portugal": "pt", "Uzbekistan": "uz",
    "Croatia": "hr", "England": "gb-eng", "Ghana": "gh", "Panama": "pa",
}


def _path(code):
    return os.path.join(FLAG_DIR, f"{code}.png")


def ensure_flags(teams=None, width=80):
    """Download any missing flag PNGs. Returns dict team -> local path."""
    os.makedirs(FLAG_DIR, exist_ok=True)
    teams = teams or list(ISO)
    out = {}
    for t in teams:
        code = ISO.get(t)
        if not code:
            continue
        p = _path(code)
        if not os.path.exists(p):
            url = f"https://flagcdn.com/w{width}/{code}.png"
            try:
                urllib.request.urlretrieve(url, p)
            except Exception as e:  # noqa
                print(f"  ! flag download failed for {t} ({code}): {e}")
                continue
        out[t] = p
    return out


_CACHE = {}


def flag_image(team):
    """Return an RGBA image array for a team's flag, or None if unavailable."""
    code = ISO.get(team)
    if not code:
        return None
    if team in _CACHE:
        return _CACHE[team]
    p = _path(code)
    if not os.path.exists(p):
        ensure_flags([team])
    if not os.path.exists(p):
        return None
    img = mpimg.imread(p)
    _CACHE[team] = img
    return img


if __name__ == "__main__":
    got = ensure_flags()
    print(f"flags available: {len(got)}/{len(ISO)}")
    missing = [t for t in ISO if t not in got]
    if missing:
        print("missing:", missing)
