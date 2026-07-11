"""Knockout-mode Monte-Carlo: simulate from the real Round-of-32 bracket forward.

Used once the group stage is complete. Fixes the R32 matches that already have a final
result and simulates the rest (R32 remainder → R16 → QF → SF → 3rd place → Final),
following the official match-id linkage in config.tournaments.
"""
from __future__ import annotations
import numpy as np

from config.tournaments import R16, QF, SF, THIRD_PLACE, FINAL, HOSTS_2026

ROUNDS = ["R32", "R16", "QF", "SF", "Final", "Bronze", "Champion"]


class KnockoutSim:
    def __init__(self, model, r32_bracket, known_results, hosts=HOSTS_2026,
                 shootout_tilt=0.20, seed=0):
        self.model = model
        self.r32 = dict(r32_bracket)                 # mid -> (a, b) for the R32 ties
        # known_results: mid -> (winner, score) for ANY decided match (R32..Final)
        self.known = {m: v[0] for m, v in known_results.items()}
        self.scores = {m: v[1] for m, v in known_results.items()}
        self.hosts = set(hosts)
        self.tilt = shootout_tilt
        self.rng = np.random.default_rng(seed)
        self.teams = sorted({t for pair in r32_bracket.values() for t in pair})
        self._wp = {}

    # ---- match win probability (host-aware, shootout-tilted) --------------
    def _setting(self, a, b):
        ha, hb = a in self.hosts, b in self.hosts
        if ha and not hb:
            return a, b, False
        if hb and not ha:
            return b, a, False
        return a, b, True

    def _win_prob(self, t1, t2):
        key = (t1, t2)
        if key in self._wp:
            return self._wp[key]
        home, away, neutral = self._setting(t1, t2)
        M = self.model.score_matrix(home, away, neutral)
        p_home = np.tril(M, -1).sum()
        p_draw = np.trace(M)
        p_away = np.triu(M, 1).sum()
        s1 = self.model.strength.get(t1, 0.0)
        s2 = self.model.strength.get(t2, 0.0)
        sh = float(np.clip(0.5 + self.tilt * np.tanh(s1 - s2), 0.05, 0.95))
        p1 = (p_home if home == t1 else p_away) + p_draw * sh
        self._wp[key] = p1
        self._wp[(t2, t1)] = 1.0 - p1
        return p1

    def _play(self, a, b):
        return a if self.rng.random() < self._win_prob(a, b) else b

    def _resolve(self, mid, a, b):
        """Known winner if the match is decided, else a sampled result."""
        return self.known[mid] if mid in self.known else self._play(a, b)

    # ---- simulation -------------------------------------------------------
    def simulate(self, n_sims):
        reached = {t: {r: 0 for r in ROUNDS} for t in self.teams}
        for t in self.teams:
            reached[t]["R32"] = n_sims  # every bracket team is in the R32

        for _ in range(n_sims):
            win = {}
            for mid, (a, b) in self.r32.items():
                w = self._resolve(mid, a, b)
                win[mid] = w
                reached[w]["R16"] += 1
            for table, rd in ((R16, "QF"), (QF, "SF")):
                for mid, (m1, m2) in table.items():
                    w = self._resolve(mid, win[m1], win[m2]); win[mid] = w
                    reached[w][rd] += 1
            sf_losers = []
            for mid, (m1, m2) in SF.items():
                a, b = win[m1], win[m2]
                w = self._resolve(mid, a, b); win[mid] = w
                reached[w]["Final"] += 1
                sf_losers.append(b if w == a else a)
            (tid, _), = THIRD_PLACE.items()
            bronze = self._resolve(tid, sf_losers[0], sf_losers[1])
            reached[bronze]["Bronze"] += 1
            (fid, (m1, m2)), = FINAL.items()
            champ = self._resolve(fid, win[m1], win[m2])
            reached[champ]["Champion"] += 1

        out = []
        for t in self.teams:
            row = {"team": t}
            for r in ROUNDS:
                row[r] = reached[t][r] / n_sims
            out.append(row)
        out.sort(key=lambda r: -r["Champion"])
        return out

    # ---- deterministic favourite bracket (for images) --------------------
    def favourite_bracket(self):
        def fav(a, b):
            return a if self._win_prob(a, b) >= 0.5 else b

        def entry(mid, a, b):
            fixed = mid in self.known
            w = self.known[mid] if fixed else fav(a, b)
            return w, (mid, a, b, w, self.scores.get(mid), fixed)

        bracket = {"R32": [], "R16": [], "QF": [], "SF": [],
                   "ThirdPlace": None, "Final": None, "Champion": None, "Bronze": None}
        win = {}
        for mid, (a, b) in self.r32.items():
            win[mid], e = entry(mid, a, b)
            bracket["R32"].append(e)
        for table, rd in ((R16, "R16"), (QF, "QF")):
            for mid, (m1, m2) in table.items():
                win[mid], e = entry(mid, win[m1], win[m2])
                bracket[rd].append(e)
        sf_losers = []
        for mid, (m1, m2) in SF.items():
            a, b = win[m1], win[m2]
            win[mid], e = entry(mid, a, b)
            bracket["SF"].append(e)
            sf_losers.append(b if win[mid] == a else a)
        (tid, _), = THIRD_PLACE.items()
        l1, l2 = sf_losers
        bronze, e = entry(tid, l1, l2)
        bracket["ThirdPlace"] = e
        bracket["Bronze"] = bronze
        (fid, (m1, m2)), = FINAL.items()
        a, b = win[m1], win[m2]
        champ, e = entry(fid, a, b)
        bracket["Final"] = e
        bracket["Champion"] = champ
        return bracket

    def fixed_result_mids(self):
        return set(self.known)
