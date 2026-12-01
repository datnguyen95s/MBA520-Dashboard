# BUS 520 – Investment Portfolio Analytics Dashboard (Python)

Interactive dashboard for the BUS 520 (EIU MBA) group project, built in **Python** with **Streamlit + Plotly + SciPy**.
10-stock portfolio (VCB, TCB, MBB, VIC, GMD, FPT, SSI, GAS, MWG, VNM), VND 10bn mandate,
estimation window 01/01/2024–30/09/2026, performance tracking 01/10/2026–30/11/2026. Vietnamese / English UI.

Live: https://bus520.fly.dev

## Files
| File | Role |
|---|---|
| `engine.py` | All finance logic: estimation (daily returns × 252, sample covariance), IPS-constrained Markowitz via `scipy.optimize.minimize` (SLSQP), efficient frontier, GMVP, tangency, max-utility for A, 15-day review/rebalancing simulation, Sharpe/Treynor/Jensen/IR/MDD, Brinson attribution |
| `app.py` | Streamlit UI – 3 tabs: Client IPS & Allocation · Performance Attribution Panel · Scenario Stress-Testing Module |
| `i18n.py` | Vietnamese / English strings |
| `scripts/fetch_data.py` | Downloads adjusted closes from VNDirect into `data/prices.json` |
| `test_engine.py`, `test_app.py` | Engine checks and a headless Streamlit run (both languages, every scenario) |

## Run locally
```bash
pip install -r requirements.txt
python scripts/fetch_data.py     # optional: refresh data
streamlit run app.py             # http://localhost:8080
```

## Method notes
- IPS constraints: w<sub>i</sub> ≥ 0, Σw<sub>i</sub> = 1, w<sub>i</sub> ≤ stock cap (default 30%), Σ sector ≤ sector cap (default 50%).
- y* = [E(R<sub>T</sub>) − R<sub>f</sub>] / (A·σ<sub>T</sub>²), capped at 100% by the IPS (no margin).
- Stress scenarios (Hormuz oil shock, Fed +1.5% with correlations → 0.85, liquidity crisis) are defined in `engine.SCENARIOS`.
- Brinson benchmark: the 30 VN30 stocks at the Q3/2026 forecast weights (ACBS), buy-and-hold from 30/09/2026.

> All results are working assumptions for coursework, not investment advice.
