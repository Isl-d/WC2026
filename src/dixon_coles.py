"""Dixon-Coles bivariate-Poisson goals model.

Linear predictors for a match (home h, away a):
    log lambda = mu0 + home*I[not neutral] + atk[h] - def[a] + beta*(s[h]-s[a])
    log mu     = mu0                       + atk[a] - def[h] + beta*(s[a]-s[h])
where s[.] is the fixed blended strength (Elo+squad) z-score from ratings.py.

P(x, y) = tau(x,y;lambda,mu,rho) * Poisson(x|lambda) * Poisson(y|mu)
with the Dixon-Coles low-score correction tau applied to 0-0/1-0/0-1/1-1.

Fit by penalized MLE (ridge on team attack/defense) with exponential time-decay
weighting. team-specific atk/def capture residual scoring tendencies; sparse
teams shrink toward 0 and lean on the strength covariate.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

MAX_GOALS = 10  # truncation for scoreline matrices


def _tau(x, y, lam, mu, rho):
    """Dixon-Coles low-score correction (vectorized over arrays x,y,lam,mu)."""
    out = np.ones_like(lam, dtype=float)
    m00 = (x == 0) & (y == 0)
    m10 = (x == 1) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m11 = (x == 1) & (y == 1)
    out[m00] = 1.0 - lam[m00] * mu[m00] * rho
    out[m10] = 1.0 + mu[m10] * rho
    out[m01] = 1.0 + lam[m01] * rho
    out[m11] = 1.0 - rho
    return np.clip(out, 1e-9, None)


class DixonColes:
    def __init__(self, xi: float = 0.0012, ridge: float = 0.05, beta_ridge: float = 0.02):
        self.xi = xi                  # time-decay rate per day
        self.ridge = ridge            # L2 penalty on atk/def
        self.beta_ridge = beta_ridge  # L2 penalty on covariate coefficients
        self.params = None
        self.teams = None
        self.idx = None
        self.strength = None          # scalar overall covariate strength per team
        self.feat = None              # {team: np.ndarray(k)} feature vectors
        self.feature_names = None

    @staticmethod
    def _as_vec(v):
        """Accept scalar or array feature values; return a 1-D float array."""
        arr = np.atleast_1d(np.asarray(v, dtype=float))
        return arr

    # ---- fitting ----------------------------------------------------------
    def fit(self, matches, features: dict, ref_date=None, min_matches: int = 3,
            feature_names=None):
        """matches: DataFrame with home_team, away_team, home_score, away_score,
        neutral, date. features: {team: array(k)} (or {team: scalar}); column 0 is
        typically Elo. ref_date: 'now' for decay (defaults
        to latest match date)."""
        df = matches.dropna(subset=["home_score", "away_score"]).copy()
        df = df.sort_values("date")
        ref = df["date"].max() if ref_date is None else ref_date

        # restrict to teams with enough recent presence
        counts = (df["home_team"].tolist() + df["away_team"].tolist())
        from collections import Counter
        c = Counter(counts)
        teams = sorted([t for t, n in c.items() if n >= min_matches])
        tset = set(teams)
        df = df[df["home_team"].isin(tset) & df["away_team"].isin(tset)]
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        h = df["home_team"].map(idx).to_numpy()
        a = df["away_team"].map(idx).to_numpy()
        x = df["home_score"].to_numpy(dtype=float)
        y = df["away_score"].to_numpy(dtype=float)
        neutral = df["neutral"].to_numpy(dtype=bool)
        days = (ref - df["date"]).dt.days.to_numpy(dtype=float)
        wts = np.exp(-self.xi * days)

        # feature matrix S (n_teams, k); column 0 is Elo by convention
        k = len(self._as_vec(next(iter(features.values()))))
        S = np.zeros((n, k))
        for t, i in idx.items():
            if t in features:
                S[i] = self._as_vec(features[t])
        sdiff = S[h] - S[a]            # (m, k) home-minus-away feature diffs

        gx = gammaln(x + 1.0)
        gy = gammaln(y + 1.0)
        x1 = (x == 1); x0 = (x == 0)
        y1 = (y == 1); y0 = (y == 0)

        # param layout: [mu0, home, beta(k), rho, atk(n), def(n)]
        def unpack(p):
            mu0, home = p[0], p[1]
            beta = p[2:2 + k]
            rho = p[2 + k]
            atk = p[3 + k:3 + k + n]
            dfn = p[3 + k + n:3 + k + 2 * n]
            return mu0, home, beta, rho, atk, dfn

        def nll(p):
            mu0, home, beta, rho, atk, dfn = unpack(p)
            rho = np.clip(rho, -0.25, 0.25)
            cov = sdiff @ beta        # (m,)
            log_lam = mu0 + home * (~neutral) + atk[h] - dfn[a] + cov
            log_mu = mu0 + atk[a] - dfn[h] - cov
            lam = np.exp(np.clip(log_lam, -4, 4))
            mu = np.exp(np.clip(log_mu, -4, 4))
            # log Poisson
            ll = (x * log_lam - lam - gx) + (y * log_mu - mu - gy)
            # tau correction (only low scores)
            tau = np.ones_like(lam)
            m00 = x0 & y0
            m10 = x1 & y0
            m01 = x0 & y1
            m11 = x1 & y1
            tau = np.where(m00, 1.0 - lam * mu * rho, tau)
            tau = np.where(m10, 1.0 + mu * rho, tau)
            tau = np.where(m01, 1.0 + lam * rho, tau)
            tau = np.where(m11, 1.0 - rho, tau)
            tau = np.clip(tau, 1e-9, None)
            ll = ll + np.log(tau)
            pen = (self.ridge * (np.sum(atk ** 2) + np.sum(dfn ** 2))
                   + self.beta_ridge * np.sum(beta ** 2))
            return -np.sum(wts * ll) + pen

        p0 = np.zeros(3 + k + 2 * n)
        p0[0] = np.log(max(df["home_score"].mean(), 0.5))  # mu0
        p0[1] = 0.25            # home
        p0[2] = 0.30            # beta[0] (Elo); others start at 0
        p0[2 + k] = -0.05       # rho
        # warm-start atk/def from the Elo feature (column 0)
        for t, i in idx.items():
            s0 = S[i, 0]
            p0[3 + k + i] = 0.15 * s0
            p0[3 + k + n + i] = -0.15 * s0

        res = minimize(nll, p0, method="L-BFGS-B",
                       options={"maxiter": 600, "maxfun": 60000,
                                "ftol": 1e-8, "gtol": 1e-6})
        self.params = res.x
        self.teams = teams
        self.idx = idx
        self._n = n
        self._k = k
        self.feature_names = feature_names or (["f%d" % i for i in range(k)])
        self.feat = {t: S[i] for t, i in idx.items()}
        beta = res.x[2:2 + k]
        self.beta = beta
        # scalar overall covariate strength per team (for simulate's shootout tilt)
        self.strength = {t: float(S[i] @ beta) for t, i in idx.items()}
        self.opt = res
        return self

    # ---- prediction -------------------------------------------------------
    def _rates(self, home, away, neutral):
        k, n = self._k, self._n
        mu0, hadv = self.params[0], self.params[1]
        beta = self.params[2:2 + k]
        rho = self.params[2 + k]
        atk = self.params[3 + k:3 + k + n]
        dfn = self.params[3 + k + n:3 + k + 2 * n]
        i, j = self.idx.get(home), self.idx.get(away)
        zero = np.zeros(k)
        fh = self.feat.get(home, zero)
        fa = self.feat.get(away, zero)
        cov = (fh - fa) @ beta
        ai, di = (atk[i], dfn[i]) if i is not None else (0.0, 0.0)
        aj, dj = (atk[j], dfn[j]) if j is not None else (0.0, 0.0)
        log_lam = mu0 + (0.0 if neutral else hadv) + ai - dj + cov
        log_mu = mu0 + aj - di - cov
        return np.exp(log_lam), np.exp(log_mu), np.clip(rho, -0.25, 0.25)

    def score_matrix(self, home, away, neutral=True):
        lam, mu, rho = self._rates(home, away, neutral)
        xs = np.arange(0, MAX_GOALS + 1)
        px = np.exp(xs * np.log(lam) - lam - gammaln(xs + 1.0))
        py = np.exp(xs * np.log(mu) - mu - gammaln(xs + 1.0))
        M = np.outer(px, py)
        # apply tau to the four low-score cells
        M[0, 0] *= 1.0 - lam * mu * rho
        M[1, 0] *= 1.0 + mu * rho
        M[0, 1] *= 1.0 + lam * rho
        M[1, 1] *= 1.0 - rho
        M = np.clip(M, 0, None)
        M /= M.sum()
        return M

    def outcome_probs(self, home, away, neutral=True):
        M = self.score_matrix(home, away, neutral)
        p_home = np.tril(M, -1).sum()
        p_draw = np.trace(M)
        p_away = np.triu(M, 1).sum()
        return p_home, p_draw, p_away

    def expected_goals(self, home, away, neutral=True):
        lam, mu, _ = self._rates(home, away, neutral)
        return lam, mu


if __name__ == "__main__":
    from src.load import load_results, split_history
    from src.elo import compute_elo
    from src.ratings import build_features

    hist, _, _ = split_history(load_results())
    recent = hist[hist["date"] >= "2018-01-01"]
    elo, _ = compute_elo(hist)
    feats, names = build_features(elo, "all")

    model = DixonColes(xi=0.0012, ridge=0.05).fit(recent, feats, feature_names=names)
    print("converged:", model.opt.success, "| nll:", round(model.opt.fun, 1),
          "| teams:", len(model.teams))
    mu0, home = model.params[0], model.params[1]
    print(f"mu0={mu0:.3f} home={home:.3f}")
    print("fitted betas:", {n: round(float(b), 3) for n, b in zip(names, model.beta)})
    for h, a in [("Spain", "France"), ("Brazil", "Croatia"), ("Argentina", "Mexico"),
                 ("England", "United States")]:
        ph, pd_, pa = model.outcome_probs(h, a, neutral=True)
        lam, mu = model.expected_goals(h, a, neutral=True)
        print(f"  {h} vs {a}: W{ph:.2f}/D{pd_:.2f}/L{pa:.2f}  xG {lam:.2f}-{mu:.2f}")
