"""Check the Python engine against the numbers from the browser version (tangency ~47.9%/22.2%, tracking -4.97%)."""
import time
import numpy as np
import engine as E

px, meta = E.load_prices()
est = E.estimate(px)
t0 = time.time()
mu, cov, rf = E.scenario_inputs(est, 'base', 0.032)
tan = E.max_sharpe(mu, cov, rf, 0.30, 0.50)
gmv, pts = E.frontier(mu, cov, rf, 0.30, 0.50)
u = E.max_utility(mu, cov, rf, 0.30, 0.50, 2.0)
print(f'opt time {time.time() - t0:.2f}s')
print('tangency', {s: round(w * 100, 2) for s, w in zip(E.STOCKS, tan['w'])}, f"E {tan['e']:.4f} s {tan['s']:.4f} sh {tan['sh']:.3f}")
print(f"gmv E {gmv['e']:.4f} s {gmv['s']:.4f}  maxU E {u['e']:.4f} s {u['s']:.4f}  frontier pts {len(pts)}")
assert abs(tan['w'].sum() - 1) < 1e-6 and tan['w'].max() <= 0.30 + 1e-6
for k in range(5):
    assert tan['w'][E.SEC == k].sum() <= 0.50 + 1e-6
path, log = E.track(px, tan['w'], 10e9, 0.05, -0.30, 0.0015, 0.001)
pf = E.performance(path, rf)
print({k: round(v, 4) for k, v in pf.items()})
for l in log:
    print(l['date'].date(), l['ev'], round(l['ret'], 4), l['who'], l['act'])
df, Rp, Rb = E.brinson(px, tan['w'])
print('brinson', round(Rp, 4), round(Rb, 4), df.round(4).to_dict('list'))
for sc in ['oil', 'fed', 'liq']:
    m, c, r = E.scenario_inputs(est, sc, 0.032)
    t = E.max_sharpe(m, c, r, 0.30, 0.50)
    print(sc, round(t['e'], 4), round(t['s'], 4), round(t['sh'], 3))
cl = E.random_cloud(mu, cov, rf, 0.30, 0.50)
print('cloud', len(cl), 'max sharpe in cloud', round(cl.sh.max(), 3))
print('A=6 cap10', round(E.max_sharpe(mu, cov, rf, 0.10, 0.50)['sh'], 3))
