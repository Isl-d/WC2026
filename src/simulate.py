"""Monte-Carlo tournament simulation (WC2026 live mode).

- Group stage: the 8 completed results are fixed; the 64 remaining fixtures are
  sampled as full scorelines from the Dixon-Coles model -> standings via FIFA
  tiebreakers -> top 2 per group + 8 best third-placed advance.
- Knockouts: best-thirds assigned to R32 slots by bipartite matching against the
  official eligible-group sets; matches resolved by win probability (draws settled
  by a strength-tilted shootout model); propagated R32 -> Final.

Hosts (USA/Mexico/Canada) get home advantage whenever they play.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment

from config.tournaments import (R32, R16, QF, SF, THIRD_PLACE, FINAL,
                                THIRD_SLOTS, HOSTS_2026)

ROUNDS = ["R32", "R16", "QF", "SF", "Final", "Bronze", "Champion"]


class Simulator:
    def __init__(self, model, groups, played, hosts=HOSTS_2026, shootout_tilt=0.20, seed=0):
        self.model = model
        self.groups = groups               # {letter: [4 teams]}
        self.hosts = set(hosts)
        self.tilt = shootout_tilt
        self.rng = np.random.default_rng(seed)
        self.teams = [t for g in groups.values() for t in g]

        # fixed results: {(home,away): (hg,ag)} for the 8 played matches
        self.fixed = {}
        for r in played.itertuples(index=False):
            self.fixed[(r.home_team, r.away_team)] = (int(r.home_score), int(r.away_score))

        self._win_cache = {}
        self._build_group_fixtures()

    # ---- match setup helpers ---------------------------------------------
    def _setting(self, t1, t2):
        """Return (home, away, neutral) deciding host advantage."""
        h1, h2 = t1 in self.hosts, t2 in self.hosts
        if h1 and not h2:
            return t1, t2, False
        if h2 and not h1:
            return t2, t1, False
        return t1, t2, True

    def _build_group_fixtures(self):
        """Per group: list of (i, j, fixed_or_None) over the 6 round-robin games,
        plus the flattened scoreline distribution for each unplayed fixture."""
        self.group_struct = {}
        self.sample_dists = []   # list of (group, i, j, cumulative-prob-vector)
        for g, teams in self.groups.items():
            games = []
            # round-robin: each unordered pair once. Orientation (who is "home")
            # only matters for host advantage / fixed-result lookup.
            for a_i in range(4):
                for b_i in range(a_i + 1, 4):
                    ta, tb = teams[a_i], teams[b_i]
                    key = None
                    if (ta, tb) in self.fixed:
                        key, hg_ag = (ta, tb), self.fixed[(ta, tb)]
                        games.append((a_i, b_i, hg_ag))
                    elif (tb, ta) in self.fixed:
                        key, hg_ag = (tb, ta), self.fixed[(tb, ta)]
                        games.append((b_i, a_i, hg_ag))
                    else:
                        home, away, neutral = self._setting(ta, tb)
                        M = self.model.score_matrix(home, away, neutral).ravel()
                        cum = np.cumsum(M)
                        hi_idx = teams.index(home)
                        ai_idx = teams.index(away)
                        self.sample_dists.append((g, hi_idx, ai_idx, cum))
                        games.append((hi_idx, ai_idx, None))
            self.group_struct[g] = (teams, games)

    # ---- knockout win probability ----------------------------------------
    def _win_prob(self, t1, t2):
        """P(t1 advances past t2) incl. shootout on draws (cached)."""
        key = (t1, t2)
        if key in self._win_cache:
            return self._win_cache[key]
        home, away, neutral = self._setting(t1, t2)
        M = self.model.score_matrix(home, away, neutral)
        p_home = np.tril(M, -1).sum()
        p_draw = np.trace(M)
        p_away = np.triu(M, 1).sum()
        # shootout tilt by blended strength
        s1 = self.model.strength.get(t1, 0.0)
        s2 = self.model.strength.get(t2, 0.0)
        sh1 = float(np.clip(0.5 + self.tilt * np.tanh(s1 - s2), 0.05, 0.95))
        if home == t1:
            p1 = p_home + p_draw * sh1
        else:
            p1 = p_away + p_draw * sh1
        self._win_cache[key] = p1
        self._win_cache[(t2, t1)] = 1.0 - p1
        return p1

    # ---- one simulated tournament ----------------------------------------
    def _sim_groups(self, pts_acc):
        """Sample one set of group results. Returns winners/runners/thirds and
        accumulates expected points/goals into pts_acc."""
        # sample all unplayed fixtures (score_matrix is 11x11 -> goals 0..10)
        draws = self.rng.random(len(self.sample_dists))
        sampled = {}
        for k, (g, hi, ai, cum) in enumerate(self.sample_dists):
            flat_idx = int(np.searchsorted(cum, draws[k]))
            hg, ag = divmod(flat_idx, 11)
            sampled[(g, hi, ai)] = (hg, ag)

        winners, runners, thirds = {}, {}, []
        for g, (teams, games) in self.group_struct.items():
            pts = np.zeros(4); gf = np.zeros(4); ga = np.zeros(4)
            for (hi, ai, fixed) in games:
                if fixed is None:
                    hg, ag = sampled[(g, hi, ai)]
                else:
                    hg, ag = fixed
                gf[hi] += hg; ga[hi] += ag
                gf[ai] += ag; ga[ai] += hg
                if hg > ag:
                    pts[hi] += 3
                elif hg < ag:
                    pts[ai] += 3
                else:
                    pts[hi] += 1; pts[ai] += 1
            gd = gf - ga
            # accumulate expectations
            for k in range(4):
                t = teams[k]
                pa = pts_acc[t]; pa[0] += pts[k]; pa[1] += gf[k]; pa[2] += ga[k]
            # rank: points, GD, GF, then head-to-head points, then random
            jitter = self.rng.random(4) * 1e-6
            keys = []
            for k in range(4):
                keys.append((pts[k], gd[k], gf[k], jitter[k]))
            order = sorted(range(4), key=lambda k: keys[k], reverse=True)
            winners[g] = teams[order[0]]
            runners[g] = teams[order[1]]
            third_team = teams[order[2]]
            thirds.append((g, third_team, pts[order[2]], gd[order[2]], gf[order[2]],
                           self.rng.random()))
        return winners, runners, thirds

    def _assign_thirds(self, thirds):
        """Pick 8 best thirds, assign to R32 third-slots by bipartite matching."""
        thirds_sorted = sorted(thirds, key=lambda x: (x[2], x[3], x[4], x[5]),
                               reverse=True)
        best = thirds_sorted[:8]
        qual_groups = [t[0] for t in best]
        group_team = {t[0]: t[1] for t in best}
        slot_ids = list(THIRD_SLOTS.keys())          # 8 R32 match ids
        # cost matrix rows=slots, cols=qual_groups
        BIG = 1e6
        cost = np.full((8, 8), BIG)
        for r, mid in enumerate(slot_ids):
            elig = set(THIRD_SLOTS[mid])
            for c, grp in enumerate(qual_groups):
                if grp in elig:
                    cost[r, c] = 0.0
        ri, ci = linear_sum_assignment(cost)
        slot_team = {}
        for r, c in zip(ri, ci):
            slot_team[slot_ids[r]] = group_team[qual_groups[c]]
        # if (rare) infeasible matching left a BIG assignment, fall back: fill any
        if any(cost[r, c] >= BIG for r, c in zip(ri, ci)):
            leftover = [group_team[g] for g in qual_groups]
            for mid in slot_ids:
                slot_team.setdefault(mid, leftover.pop())
        return slot_team, set(group_team.values())

    def _play(self, t1, t2):
        return t1 if self.rng.random() < self._win_prob(t1, t2) else t2

    def simulate(self, n_sims):
        teams = self.teams
        reached = {t: {r: 0 for r in ROUNDS} for t in teams}
        pts_acc = {t: [0.0, 0.0, 0.0] for t in teams}  # points, GF, GA

        for _ in range(n_sims):
            winners, runners, thirds = self._sim_groups(pts_acc)
            slot_team, third_set = self._assign_thirds(thirds)

            # R32 slot resolution
            def resolve(spec):
                kind, ref = spec
                if kind == "W":
                    return winners[ref]
                if kind == "R":
                    return runners[ref]
                return None  # third handled via slot_team

            advancing = set(winners.values()) | set(runners.values()) | third_set
            for t in advancing:
                reached[t]["R32"] += 1

            # build R32 matchups
            win_of = {}
            for mid, (s1, s2) in R32.items():
                a = slot_team[mid] if s1[0] == "T" else resolve(s1)
                b = slot_team[mid] if s2[0] == "T" else resolve(s2)
                win_of[mid] = self._play(a, b)
            for mid, w in win_of.items():
                reached[w]["R16"] += 1

            for table, rd in ((R16, "QF"), (QF, "SF")):
                for mid, (m1, m2) in table.items():
                    w = self._play(win_of[m1], win_of[m2])
                    win_of[mid] = w
                    reached[w][rd] += 1
            # semifinals: capture losers for the third-place play-off
            sf_losers = []
            for mid, (m1, m2) in SF.items():
                a, b = win_of[m1], win_of[m2]
                w = self._play(a, b)
                win_of[mid] = w
                reached[w]["Final"] += 1
                sf_losers.append(b if w == a else a)
            # third-place play-off (match 103)
            bronze = self._play(sf_losers[0], sf_losers[1])
            reached[bronze]["Bronze"] += 1
            # final (match 104)
            (fid, (m1, m2)), = FINAL.items()
            champ = self._play(win_of[m1], win_of[m2])
            win_of[fid] = champ
            reached[champ]["Champion"] += 1

        # normalize
        out = []
        for t in teams:
            row = {"team": t}
            for r in ROUNDS:
                row[r] = reached[t][r] / n_sims
            p, gf, ga = pts_acc[t]
            row["exp_pts"] = p / n_sims
            row["exp_gf"] = gf / n_sims
            row["exp_ga"] = ga / n_sims
            row["exp_gd"] = (gf - ga) / n_sims
            out.append(row)
        out.sort(key=lambda r: -r["Champion"])
        return out

    # ---- deterministic favourite-path bracket (for display) --------------
    def expected_bracket(self):
        """Most-likely bracket: rank groups by expected points, advance the
        higher-win-probability team at each knockout. Returns a dict per round."""
        # expected group standings
        winners, runners, thirds = {}, {}, []
        for g, (teams, games) in self.group_struct.items():
            epts = np.zeros(4); egf = np.zeros(4); ega = np.zeros(4)
            for (hi, ai, fixed) in games:
                th, ta = teams[hi], teams[ai]
                if fixed is not None:
                    hg, ag = fixed
                    epts[hi] += 3 if hg > ag else (1 if hg == ag else 0)
                    epts[ai] += 3 if ag > hg else (1 if hg == ag else 0)
                    egf[hi] += hg; ega[hi] += ag; egf[ai] += ag; ega[ai] += hg
                else:
                    home, away, neutral = self._setting(th, ta)
                    ph, pdd, pa = self.model.outcome_probs(home, away, neutral)
                    lam, mu = self.model.expected_goals(home, away, neutral)
                    hi2 = teams.index(home); ai2 = teams.index(away)
                    epts[hi2] += 3 * ph + pdd; epts[ai2] += 3 * pa + pdd
                    egf[hi2] += lam; ega[hi2] += mu; egf[ai2] += mu; ega[ai2] += lam
            egd = egf - ega
            order = sorted(range(4), key=lambda k: (epts[k], egd[k], egf[k]), reverse=True)
            winners[g] = teams[order[0]]
            runners[g] = teams[order[1]]
            thirds.append((g, teams[order[2]], epts[order[2]], egd[order[2]], egf[order[2]], 0))
        slot_team, _ = self._assign_thirds(thirds)

        def resolve(spec):
            return winners[spec[1]] if spec[0] == "W" else runners[spec[1]]

        def favourite(a, b):
            return a if self._win_prob(a, b) >= 0.5 else b

        bracket = {"R32": [], "R16": [], "QF": [], "SF": [], "ThirdPlace": None,
                   "Final": None, "Champion": None, "Bronze": None}
        win_of = {}
        for mid, (s1, s2) in R32.items():
            a = slot_team[mid] if s1[0] == "T" else resolve(s1)
            b = slot_team[mid] if s2[0] == "T" else resolve(s2)
            w = favourite(a, b)
            win_of[mid] = w
            bracket["R32"].append((mid, a, b, w))
        for table, rd in ((R16, "R16"), (QF, "QF")):
            for mid, (m1, m2) in table.items():
                a, b = win_of[m1], win_of[m2]
                w = favourite(a, b)
                win_of[mid] = w
                bracket[rd].append((mid, a, b, w))
        sf_losers = []
        for mid, (m1, m2) in SF.items():
            a, b = win_of[m1], win_of[m2]
            w = favourite(a, b)
            win_of[mid] = w
            bracket["SF"].append((mid, a, b, w))
            sf_losers.append(b if w == a else a)
        (tid, _), = THIRD_PLACE.items()
        l1, l2 = sf_losers
        bronze = favourite(l1, l2)
        bracket["ThirdPlace"] = (tid, l1, l2, bronze)
        bracket["Bronze"] = bronze
        (fid, (m1, m2)), = FINAL.items()
        a, b = win_of[m1], win_of[m2]
        champ = favourite(a, b)
        bracket["Final"] = (fid, a, b, champ)
        bracket["Champion"] = champ
        bracket["winners"] = winners
        bracket["runners"] = runners
        return bracket
