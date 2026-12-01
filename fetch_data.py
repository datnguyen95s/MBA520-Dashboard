"""Fetch adjusted daily closes from VNDirect (public, no key) and write data/prices.json for the dashboard.

Usage:  python3 scripts/fetch_data.py            (stdlib only, no pip install needed)

- Portfolio universe: the team's 10 stocks + VN30 index (benchmark).
- VN30 constituents are also fetched so the dashboard can run Brinson attribution against VN30 sectors.
- VNDirect prices are adjusted for dividends/splits and quoted in thousand VND -> converted to VND.
"""
import datetime as dt
import json
import os
import time
import urllib.request

START, END = '2024-01-01', '2026-11-30'
PORTFOLIO = ['VCB', 'TCB', 'MBB', 'VIC', 'GMD', 'FPT', 'SSI', 'GAS', 'MWG', 'VNM']
VN30 = ['FPT', 'HPG', 'VIC', 'MWG', 'MSN', 'VHM', 'TCB', 'LPB', 'VPB', 'MCH', 'VNM', 'ACB', 'STB', 'MBB', 'HDB',
        'VJC', 'VCB', 'SHB', 'SSI', 'CTG', 'VIB', 'VRE', 'SSB', 'VPL', 'GAS', 'BSR', 'BID', 'TCX', 'SAB', 'GVR']
UA = {'User-Agent': 'Mozilla/5.0 (BUS520 student project; public data only)'}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'prices.json')


def fetch(symbol):
    t0 = int(dt.datetime.fromisoformat(START).replace(tzinfo=dt.timezone.utc).timestamp())
    t1 = int((dt.datetime.fromisoformat(END) + dt.timedelta(days=1)).replace(tzinfo=dt.timezone.utc).timestamp())
    url = f'https://dchart-api.vndirect.com.vn/dchart/history?resolution=D&symbol={symbol}&from={t0}&to={t1}'
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                p = json.load(r)
            break
        except Exception:
            if i == 2:
                raise
            time.sleep(3 * (i + 1))
    if p.get('s') != 'ok':
        return {}
    mult = 1 if symbol == 'VN30' else 1000
    return {dt.datetime.fromtimestamp(t, dt.timezone.utc).date().isoformat(): round(float(c) * mult, 2)
            for t, c in zip(p['t'], p['c'])
            if c and dt.datetime.fromtimestamp(t, dt.timezone.utc).date().isoformat() <= END}


series = {}
for s in sorted(set(PORTFOLIO + VN30 + ['VN30'])):
    series[s] = fetch(s)
    print(f'{s:5} {len(series[s]):4} days  last {max(series[s]) if series[s] else "-"}')
    time.sleep(0.3)

dates = sorted(series['VN30'])  # trading calendar = days the index printed
out = {'source': 'VNDirect dchart-api (adjusted close, VND; VN30 index in points)',
       'fetched_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat(timespec='seconds'),
       'start': START, 'end': END, 'dates': dates,
       'prices': {s: [series[s].get(d) for d in dates] for s in series}}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, 'w'), separators=(',', ':'))
print('wrote', OUT, len(dates), 'dates')
