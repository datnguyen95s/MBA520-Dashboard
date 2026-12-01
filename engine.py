"""BUS 520 portfolio engine: estimation, IPS-constrained Markowitz optimisation (SciPy SLSQP), 15-day review tracking,
risk-adjusted performance and Brinson attribution. Pure Python (numpy / pandas / scipy); no UI code here."""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
STOCKS = ['VCB', 'TCB', 'MBB', 'VIC', 'GMD', 'FPT', 'SSI', 'GAS', 'MWG', 'VNM']
SEC = np.array([0, 0, 0, 1, 1, 1, 2, 3, 4, 4])          # group of each stock (6 groups incl. "other")
NG = 6
DOC_PRICE = np.array([92500, 23800, 25200, 43100, 65000, 132000, 31500, 74000, 68500, 67000], float)
DOC_FAIR = np.array([110000, 30000, 31000, 58000, 80000, 160000, 39000, 90000, 84000, 79000], float)
DOC_WEIGHTS = np.array([0.12, 0.09, 0.09, 0.15, 0.10, 0.10, 0.15, 0.10, 0.05, 0.05])
# VN30 forecast weights Q3/2026 (ACBS) -> team's groups, for Brinson
VN30 = {'FPT': (10.00, 1), 'HPG': (8.93, 5), 'VIC': (7.82, 1), 'MWG': (6.94, 4), 'MSN': (5.29, 4), 'VHM': (5.26, 5), 'TCB': (4.92, 0),
        'LPB': (4.63, 0), 'VPB': (4.43, 0), 'MCH': (4.08, 4), 'VNM': (4.05, 4), 'ACB': (3.88, 0), 'STB': (3.83, 0), 'MBB': (3.70, 0),
        'HDB': (3.54, 0), 'VJC': (3.41, 5), 'VCB': (2.07, 0), 'SHB': (2.01, 0), 'SSI': (1.85, 2), 'CTG': (1.48, 0), 'VIB': (1.45, 0),
        'VRE': (1.05, 5), 'SSB': (0.93, 0), 'VPL': (0.87, 5), 'GAS': (0.73, 3), 'BSR': (0.65, 3), 'BID': (0.64, 0), 'TCX': (0.63, 2),
        'SAB': (0.52, 5), 'GVR': (0.41, 5)}
EST_END = '2026-09-30'
CHECKPOINTS = ['2026-10-15', '2026-10-30', '2026-11-15', '2026-11-30']
# annual expected-return shift per group (5 investable groups), volatility multiplier, correlation target, R_f shift
SCENARIOS = {
    'base': dict(mu=[0, 0, 0, 0, 0], vol=1.0, rho=None, rf=0.0),
    'oil': dict(mu=[-0.01, -0.02, -0.02, 0.08, -0.04], vol=1.2, rho=None, rf=0.0),
    'fed': dict(mu=[-0.03, -0.03, -0.06, -0.03, -0.03], vol=1.15, rho=0.85, rf=0.015),
    'liq': dict(mu=[-0.10, -0.10, -0.15, -0.10, -0.10], vol=1.8, rho=0.90, rf=0.0),
}


def load_prices(path=os.path.join(HERE, 'data', 'prices.json')):
    d = json.load(open(path))
    df = pd.DataFrame(d['prices'], index=pd.to_datetime(d['dates']))
    return df, d


def estimate(px):
    """Annualised mean (daily simple returns x 252), sample covariance x 252, betas vs VN30, on data up to EST_END."""
    est = px.loc[:EST_END]
    r = est[STOCKS].pct_change().dropna()
    bm = est['VN30'].pct_change().dropna()
    mu = r.mean().values * 252
    cov = r.cov().values * 252                      # pandas .cov() = sample covariance (COVARIANCE.S)
    beta = np.array([np.cov(r[s], bm)[0, 1] / bm.var() for s in STOCKS])
    return dict(mu=mu, cov=cov, sig=np.sqrt(np.diag(cov)), beta=beta, days=len(r),
                bm_mu=bm.mean() * 252, bm_sig=bm.std() * np.sqrt(252))


def scenario_inputs(E, key, rf):
    sc = SCENARIOS[key]
    mu = E['mu'] + np.array([sc['mu'][g] for g in SEC])
    sig = E['sig'] * sc['vol']
    corr = E['cov'] / np.outer(E['sig'], E['sig'])
    if sc['rho'] is not None:
        corr = corr + 0.7 * (sc['rho'] - corr)
        np.fill_diagonal(corr, 1.0)
    return mu, corr * np.outer(sig, sig), rf + sc['rf']


# ---------- constrained optimisation ----------
def feasible(cap, seccap):
    return sum(min(seccap, cap * int((SEC == k).sum())) for k in range(NG)) >= 1 - 1e-9


def _constraints(seccap):
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]
    for k in range(5):
        idx = np.where(SEC == k)[0]
        cons.append({'type': 'ineq', 'fun': lambda w, idx=idx: seccap - w[idx].sum()})
    return cons


def _solve(obj, cap, seccap, extra=(), x0=None):
    n = len(STOCKS)
    x0 = np.full(n, 1 / n) if x0 is None else x0
    res = minimize(obj, x0, method='SLSQP', bounds=[(0, cap)] * n, constraints=_constraints(seccap) + list(extra),
                   options={'maxiter': 500, 'ftol': 1e-12})
    w = np.clip(res.x, 0, cap)
    return w / w.sum()


def stats(w, mu, cov, rf):
    e, s = float(w @ mu), float(np.sqrt(w @ cov @ w))
    return dict(w=w, e=e, s=s, sh=(e - rf) / s)


def max_sharpe(mu, cov, rf, cap, seccap):
    best = None
    for x0 in (None, np.eye(len(STOCKS))[int(np.argmax(mu))] * 0.5 + 0.05):  # two starts, keep the better one
        if x0 is not None:
            x0 = x0 / x0.sum()
        w = _solve(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), cap, seccap, x0=x0)
        st = stats(w, mu, cov, rf)
        if best is None or st['sh'] > best['sh']:
            best = st
    return best


def min_variance(mu, cov, rf, cap, seccap):
    return stats(_solve(lambda w: w @ cov @ w, cap, seccap), mu, cov, rf)


def max_utility(mu, cov, rf, cap, seccap, A):
    return stats(_solve(lambda w: -(w @ mu - 0.5 * A * (w @ cov @ w)), cap, seccap), mu, cov, rf)


def max_return(mu, cap, seccap):
    """Greedy is exact for this LP (box + laminar sector caps + budget)."""
    w, left, secleft = np.zeros(len(mu)), 1.0, np.full(NG, seccap)
    for i in np.argsort(-mu):
        x = min(cap, secleft[SEC[i]], left)
        w[i], left, secleft[SEC[i]] = x, left - x, secleft[SEC[i]] - x
    return w


def frontier(mu, cov, rf, cap, seccap, n=25):
    gmv = min_variance(mu, cov, rf, cap, seccap)
    e_max = float(max_return(mu, cap, seccap) @ mu)
    pts = [gmv]
    for target in np.linspace(gmv['e'], e_max, n)[1:]:
        w = _solve(lambda w: w @ cov @ w, cap, seccap, extra=[{'type': 'eq', 'fun': lambda w, t=target: w @ mu - t}], x0=pts[-1]['w'])
        pts.append(stats(w, mu, cov, rf))
    return gmv, pts


def random_cloud(mu, cov, rf, cap, seccap, n=1500, seed=7):
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.full(len(STOCKS), 0.6), size=n * 3)
    for _ in range(25):
        W = W / W.sum(1, keepdims=True)
        W = np.minimum(W, cap)
        for k in range(5):
            m = SEC == k
            s = W[:, m].sum(1, keepdims=True)
            W[:, m] = np.where(s > seccap, W[:, m] * seccap / np.maximum(s, 1e-12), W[:, m])
    ok = np.abs(W.sum(1) - 1) < 0.01
    W = W[ok][:n]
    W = W / W.sum(1, keepdims=True)
    e = W @ mu
    s = np.sqrt(np.einsum('ij,jk,ik->i', W, cov, W))
    return pd.DataFrame({'s': s, 'e': e, 'sh': (e - rf) / s})


# ---------- tracking 01/10 – 30/11 ----------
def track(px, w0, capital, band, stop, fee, tax):
    """Buy at the 30/09 close, review on the 4 checkpoints, rebalance to target if any |drift| > band, stop-loss check daily.
    Returns daily value path (day 0 = capital before the buy fee) and the review log (event codes, localised in the UI)."""
    tr = px.loc[EST_END:]
    dates, P = tr.index, tr[STOCKS].values
    sh = capital * w0 * (1 - fee) / P[0]
    V, log = [capital], [dict(date=dates[0], ev=('ev0',), ret=float(sh @ P[0]) / capital - 1, drift=0.0, who='', act=('a_buy', fee))]
    cps = [int(np.searchsorted(dates, pd.Timestamp(c))) for c in CHECKPOINTS]
    cash = None
    for t in range(1, len(dates)):
        if cash is not None:
            V.append(cash)
            continue
        val = float(sh @ P[t])
        V.append(val)
        if val / capital - 1 <= stop:
            cash = val * (1 - fee - tax)
            V[t] = cash
            log.append(dict(date=dates[t], ev=('ev_stop',), ret=cash / capital - 1, drift=None, who='', act=('a_stop',)))
            continue
        if t in cps:
            k = cps.index(t)
            w = sh * P[t] / val
            dev = w - w0
            j = int(np.argmax(np.abs(dev)))
            act = ('a_close',) if k == len(CHECKPOINTS) - 1 else ('a_hold',)
            if k < len(CHECKPOINTS) - 1 and abs(dev[j]) > band:
                cur, tgt = sh * P[t], w0 * val
                cost = np.clip(cur - tgt, 0, None).sum() * (fee + tax) + np.clip(tgt - cur, 0, None).sum() * fee
                nv = val - cost
                sh = w0 * nv / P[t]
                V[t] = nv
                act = ('a_reb', cost)
            log.append(dict(date=dates[t], ev=('evk', k + 1), ret=V[t] / capital - 1, drift=float(dev[j]), who=STOCKS[j], act=act))
    return pd.DataFrame({'port': V, 'bm': tr['VN30'].values}, index=dates), log


def performance(path, rf):
    rp, rb = path['port'].pct_change().dropna(), path['bm'].pct_change().dropna()
    n = len(rp)
    cumP, cumB = path['port'].iloc[-1] / path['port'].iloc[0] - 1, path['bm'].iloc[-1] / path['bm'].iloc[0] - 1
    annP, annB = (1 + cumP) ** (252 / n) - 1, (1 + cumB) ** (252 / n) - 1
    sP, sB = rp.std() * np.sqrt(252), rb.std() * np.sqrt(252)
    beta = np.cov(rp, rb)[0, 1] / rb.var()
    te = (rp - rb).std() * np.sqrt(252)
    mdd = lambda v: float((v / v.cummax() - 1).min())
    return dict(n=n, cumP=cumP, cumB=cumB, annP=annP, annB=annB, sP=sP, sB=sB, beta=beta,
                shP=(annP - rf) / sP, shB=(annB - rf) / sB, trP=(annP - rf) / beta, trB=annB - rf,
                alpha=annP - (rf + beta * (annB - rf)), te=te, ir=(annP - annB) / te,
                mddP=mdd(path['port']), mddB=mdd(path['bm']))


def brinson(px, w0):
    """Brinson–Hood–Beebower vs a VN30 rebuilt at Q3/2026 forecast weights, buy-and-hold 30/09 -> last date."""
    a, b = px.loc[EST_END], px.iloc[-1]
    ret = (b / a - 1)
    wp, rpn = np.zeros(NG), np.zeros(NG)
    for i, s in enumerate(STOCKS):
        wp[SEC[i]] += w0[i]
        rpn[SEC[i]] += w0[i] * ret[s]
    wbr, rbn = np.zeros(NG), np.zeros(NG)
    for s, (wt, g) in VN30.items():
        if pd.notna(ret.get(s)):
            wbr[g] += wt
            rbn[g] += wt * ret[s]
    wb = wbr / wbr.sum()
    rb = np.divide(rbn, wbr, out=np.zeros(NG), where=wbr > 0)
    rp = np.divide(rpn, wp, out=rb.copy(), where=wp > 0)
    Rb, Rp = float(wb @ rb), float(wp @ rp)
    df = pd.DataFrame({'wp': wp, 'wb': wb, 'rp': np.where(wp > 0, rp, np.nan), 'rb': rb,
                       'alloc': (wp - wb) * (rb - Rb), 'sel': wb * (rp - rb), 'inter': (wp - wb) * (rp - rb)})
    return df, Rp, Rb
