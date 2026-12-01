"""BUS 520 – Investment Portfolio Analytics Dashboard (Streamlit + Plotly + SciPy).
Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E
from i18n import T

st.set_page_config(page_title='BUS 520 – Portfolio Analytics Dashboard', page_icon='◆', layout='wide')

# ---------- theme ----------
ACC, ACC2, POS, NEG, INK, MUTE, CARD, LINE = '#14b8a6', '#f59e0b', '#34d399', '#f87171', '#e6edf7', '#8b9bb4', '#111a2e', '#22304d'
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTabs button, input, select {{ font-family: 'Be Vietnam Pro', system-ui, sans-serif !important; }}
.block-container {{ padding-top: 1.2rem; max-width: 1500px; }}
.hero {{ padding: 20px 24px; border-radius: 16px; background: linear-gradient(120deg, #0f766e 0%, #0b1120 55%, #3b2a0a 100%);
         border: 1px solid {LINE}; margin-bottom: 14px; }}
.hero h1 {{ margin: 0; font-size: 22px; letter-spacing: .6px; color: {INK}; }} .hero h1::before {{ content: '◆ '; color: {ACC2}; }}
.hero p {{ margin: 6px 0 0; color: #c7d2e3; font-size: 14px; }} .hero small {{ color: {MUTE}; }}
.kpi {{ background: {CARD}; border: 1px solid {LINE}; border-left: 4px solid {ACC}; border-radius: 12px; padding: 12px 14px; height: 100%; }}
.kpi.alt {{ border-left-color: {ACC2}; }}
.kpi span {{ display: block; color: {MUTE}; font-size: 11px; text-transform: uppercase; letter-spacing: .8px; }}
.kpi b {{ font-size: 16px; color: {INK}; }}
table.t {{ border-collapse: collapse; width: 100%; font-size: 13px; background: {CARD}; border-radius: 12px; overflow: hidden; }}
table.t th {{ background: #16223b; color: {ACC}; font-size: 12px; text-transform: uppercase; letter-spacing: .4px; padding: 8px 10px; text-align: right; }}
table.t td {{ padding: 7px 10px; border-bottom: 1px solid {LINE}; text-align: right; color: {INK}; }}
table.t td:first-child, table.t th:first-child {{ text-align: left; font-weight: 600; }}
table.t td.l {{ text-align: left; white-space: normal; color: #c7d2e3; }}
.pos {{ color: {POS} !important; }} .neg {{ color: {NEG} !important; }}
.note {{ color: {MUTE}; font-size: 12px; line-height: 1.55; }}
h3 {{ font-size: 16px !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; background: {CARD}; border-radius: 999px; padding: 4px; border: 1px solid {LINE}; width: max-content; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 999px; padding: 6px 16px; }}
.stTabs [aria-selected="true"] {{ background: {ACC}; color: #04201d !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
</style>""", unsafe_allow_html=True)


def fig_layout(fig, title, **kw):
    ax = dict(gridcolor=LINE, zerolinecolor='#334155', linecolor=LINE)
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK)), paper_bgcolor=CARD, plot_bgcolor=CARD,
                      font=dict(family="'Be Vietnam Pro', sans-serif", size=12, color='#c7d2e3'),
                      margin=dict(l=55, r=20, t=50, b=45), legend=dict(bgcolor='rgba(0,0,0,0)', orientation='h', y=-0.18),
                      colorway=[ACC, ACC2, '#38bdf8', '#f43f5e', '#a78bfa', POS, '#fb923c', '#e879f9', '#facc15', '#60a5fa'], **kw)
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    return fig


def pct(x, d=2):
    return '—' if x is None or not np.isfinite(x) else f'{x * 100:.{d}f}%'


def num(x, d=2):
    return '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'


def cls(x):
    return 'pos' if x > 0 else ('neg' if x < 0 else '')


def html_table(head, rows):
    h = ''.join(f'<th>{c}</th>' for c in head)
    body = ''
    for r in rows:
        body += '<tr>' + ''.join(f'<td class="{c[1]}">{c[0]}</td>' if isinstance(c, tuple) else f'<td>{c}</td>' for c in r) + '</tr>'
    st.markdown(f'<table class="t"><tr>{h}</tr>{body}</table>', unsafe_allow_html=True)


# ---------- data & cached computations ----------
@st.cache_data
def load():
    px, meta = E.load_prices()
    return px, meta, E.estimate(px)


@st.cache_data(show_spinner=False)
def optimise(scen, rf, cap, seccap, A):
    _, _, est = load()
    mu, cov, rf2 = E.scenario_inputs(est, scen, rf)
    tan = E.max_sharpe(mu, cov, rf2, cap, seccap)
    gmv, pts = E.frontier(mu, cov, rf2, cap, seccap)
    util = E.max_utility(mu, cov, rf2, cap, seccap, A)
    cloud = E.random_cloud(mu, cov, rf2, cap, seccap)
    return dict(mu=mu, cov=cov, rf=rf2, tan=tan, gmv=gmv, pts=pts, util=util, cloud=cloud)


px, meta, est = load()

# ---------- sidebar ----------
LANGS = {'🇻🇳 Tiếng Việt': 'vi', '🇬🇧 English': 'en'}
lang = LANGS[st.sidebar.radio('Ngôn ngữ / Language', list(LANGS), horizontal=True)]
L = T[lang]
fmt_vnd = (lambda x: f'{x:,.0f}'.replace(',', '.')) if lang == 'vi' else (lambda x: f'{x:,.0f}')
sb = st.sidebar
sb.markdown(f'### {L["side_title"]}')
capital = sb.number_input(L['l_capital'], min_value=1.0, value=10.0, step=1.0) * 1e9
A = sb.slider(L['l_A'], 1.0, 6.0, 2.0, 0.1)
cap = sb.slider(L['l_cap'], 10, 50, 30, 5) / 100
seccap = sb.slider(L['l_seccap'], 20, 60, 50, 5) / 100
rf = sb.number_input(L['l_rf'], value=3.2, step=0.1) / 100
sb.divider()
WM = {L['o_opt']: 'opt', L['o_doc']: 'doc'}
wmode = WM[sb.selectbox(L['l_wmode'], list(WM))]
band = sb.number_input(L['l_band'], value=5.0, step=0.5, min_value=0.5) / 100
stop = sb.number_input(L['l_stop'], value=-30.0, step=1.0, max_value=-1.0) / 100
fee = sb.number_input(L['l_fee'], value=0.15, step=0.01, min_value=0.0) / 100
tax = sb.number_input(L['l_tax'], value=0.10, step=0.01, min_value=0.0) / 100

st.markdown(f'<div class="hero"><h1>{L["title"]}</h1><p>{L["subtitle"]}</p>'
            f'<small>{L["src"].format(s=meta["source"], d=meta["fetched_at"][:10], n=est["days"])}</small></div>', unsafe_allow_html=True)

if not E.feasible(cap, seccap):
    st.warning(L['infeasible'])
    st.stop()

base = optimise('base', rf, cap, seccap, A)
w = E.DOC_WEIGHTS.copy() if wmode == 'doc' else base['tan']['w']
tab1, tab2, tab3 = st.tabs([L['tab1'], L['tab2'], L['tab3']])

# ---------- Tab 1 ----------
with tab1:
    k = st.columns(5)
    kp = [(L['k_capital'], f"{capital / 1e9:,.0f} {L['bn']}"), (L['k_target'], L['k_target_v']), (L['k_stop'], f"{stop * 100:.0f}% ({L['months2']})"),
          (L['k_review'], L['k_review_v']), (L['k_esg'], L['k_esg_v'])]
    for i, (a, b) in enumerate(kp):
        k[i].markdown(f'<div class="kpi {"alt" if i % 2 else ""}"><span>{a}</span><b>{b}</b></div>', unsafe_allow_html=True)
    st.write('')
    c1, c2 = st.columns(2)
    f = go.Figure(go.Pie(labels=E.STOCKS, values=np.round(w * 100, 2), hole=0.45, textinfo='label+percent',
                         hovertemplate='%{label}: %{value:.2f}%<extra></extra>'))
    c1.plotly_chart(fig_layout(f, L['c_donut']), width='stretch')
    ids, labels, parents, values = [], [], [], []
    for g in range(5):
        ids.append(f'g{g}'); labels.append(L['groups'][g]); parents.append(''); values.append(float(w[E.SEC == g].sum()))
    for i, s in enumerate(E.STOCKS):
        ids.append(s); labels.append(s); parents.append(f'g{E.SEC[i]}'); values.append(float(w[i]))
    f = go.Figure(go.Sunburst(ids=ids, labels=labels, parents=parents, values=values, branchvalues='total',
                              hovertemplate='%{label}: %{value:.1%}<extra></extra>'))
    c2.plotly_chart(fig_layout(f, L['c_sun']), width='stretch')
    st.markdown(f'### {L["h_stocks"]}')
    p30 = px.loc[E.EST_END, E.STOCKS].values
    rows = []
    for i, s in enumerate(E.STOCKS):
        up = E.DOC_FAIR[i] / p30[i] - 1
        rows.append([s, L['subsector'][i], pct(w[i], 1), fmt_vnd(w[i] * capital), fmt_vnd(E.DOC_PRICE[i]), fmt_vnd(p30[i]), fmt_vnd(E.DOC_FAIR[i]),
                     (pct(up, 1), cls(up)), (pct(est['mu'][i], 1), cls(est['mu'][i])), pct(est['sig'][i], 1), num(est['beta'][i]), (L['thesis'][i], 'l')])
    html_table(L['th_alloc'], rows)
    st.markdown(f'<p class="note">{L["note_prices"]}</p>', unsafe_allow_html=True)

# ---------- Tab 2 ----------
with tab2:
    path, log = E.track(px, w, capital, band, stop, fee, tax)
    pf = E.performance(path, rf)
    idx = path['port'] / path['port'].iloc[0] * 100
    bmi = path['bm'] / path['bm'].iloc[0] * 100
    f = go.Figure()
    f.add_scatter(x=path.index, y=idx, name=L['port'], line=dict(color=ACC, width=2.6))
    f.add_scatter(x=path.index, y=bmi, name=L['bench'], line=dict(color='#cbd5e1', width=2))
    f.add_scatter(x=[path.index[0], path.index[-1]], y=[100 * (1 + stop)] * 2, name=L['stopline'], line=dict(color=NEG, dash='dash', width=1))
    for c in E.CHECKPOINTS:
        f.add_vline(x=pd.Timestamp(c), line_dash='dot', line_color='#94a3b8')
    st.plotly_chart(fig_layout(f, L['c_cum'], height=460, yaxis_title=L['points']), width='stretch')
    st.markdown(f'### {L["h_perf"]}')
    R = lambda name, frm, a, b, j: [name, frm, a, b, (j, 'l')]
    html_table(L['th_perf'], [
        R(L['m_cum'], L['f_cum'], (pct(pf['cumP']), cls(pf['cumP'])), (pct(pf['cumB']), cls(pf['cumB'])),
          L['j_beat'](pf['cumP'] >= pf['cumB'], pct(abs(pf['cumP'] - pf['cumB'])), pf['n'])),
        R(L['m_ann'], f'(1 + R)^(252/{pf["n"]}) − 1', (pct(pf['annP']), cls(pf['annP'])), (pct(pf['annB']), cls(pf['annB'])), L['j_target'](pf['annP'] >= 0.2)),
        R(L['m_sd'], L['f_sd'], pct(pf['sP']), pct(pf['sB']), ''),
        R('Sharpe Ratio', '(Rp − Rf) / σp', num(pf['shP']), num(pf['shB']), L['j_sharpe']),
        R('Beta', 'Cov(Rp,Rm) / Var(Rm)', num(pf['beta']), '1.00', L['j_beta']),
        R('Treynor Ratio', '(Rp − Rf) / βp', num(pf['trP']), num(pf['trB']), L['j_treynor']),
        R("Jensen's Alpha", 'Rp − [Rf + βp(Rm − Rf)]', (pct(pf['alpha']), cls(pf['alpha'])), '0.00%', L['j_alpha']),
        R(L['m_te'], 'σ(Rp − Rb) × √252', pct(pf['te']), '—', ''),
        R('Information Ratio', '(Rp − Rb) / TE', num(pf['ir']), '—', L['j_ir']),
        R(L['m_mdd'], L['f_mdd'], (pct(pf['mddP']), 'neg'), (pct(pf['mddB']), 'neg'), L['j_mdd'](pf['mddP'] > stop, pct(stop, 0))),
    ])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'### {L["h_log"]}')

        def tx(code):
            key, *args = code
            v = L[key]
            if key == 'a_buy':
                return v(pct(args[0]))
            if key == 'a_reb':
                return v(fmt_vnd(args[0]))
            return v(*args) if args else v
        html_table(L['th_log'], [[tx(l['ev']), l['date'].strftime('%d/%m/%Y'), (pct(l['ret']), cls(l['ret'])),
                                  '—' if l['drift'] is None else f"{l['who']} {l['drift'] * 100:+.1f} {L['pp']}", (tx(l['act']), 'l')] for l in log])
    with c2:
        dd = lambda v: (v / v.cummax() - 1) * 100
        f = go.Figure()
        f.add_scatter(x=path.index, y=dd(path['port']), name=L['dd_port'], fill='tozeroy', line=dict(color=NEG))
        f.add_scatter(x=path.index, y=dd(path['bm']), name='VN30', line=dict(color='#cbd5e1'))
        st.plotly_chart(fig_layout(f, L['c_dd'], yaxis_ticksuffix='%'), width='stretch')
    st.markdown(f'### {L["h_brinson"]}')
    bdf, Rp, Rb = E.brinson(px, w)
    a, s_, it = bdf['alloc'].sum(), bdf['sel'].sum(), bdf['inter'].sum()
    c1, c2 = st.columns(2)
    f = go.Figure(go.Waterfall(x=['Allocation', 'Selection', 'Interaction', L['total_active']], measure=['relative', 'relative', 'relative', 'total'],
                               y=[a * 100, s_ * 100, it * 100, (a + s_ + it) * 100], text=[pct(x) for x in (a, s_, it, a + s_ + it)], textposition='outside',
                               increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)), totals=dict(marker=dict(color=ACC))))
    c1.plotly_chart(fig_layout(f, L['c_brinson'](pct(Rp), pct(Rb)), yaxis_ticksuffix='%'), width='stretch')
    with c2:
        html_table(L['th_brinson'], [[L['groups'][g], pct(r.wp, 1), pct(r.wb, 1), pct(r.rp) if np.isfinite(r.rp) else '—', pct(r.rb),
                                      (pct(r.alloc), cls(r.alloc)), (pct(r.sel), cls(r.sel)), (pct(r.inter), cls(r.inter))] for g, r in bdf.iterrows()])
    st.markdown(f'<p class="note">{L["note_brinson"]}</p>', unsafe_allow_html=True)

# ---------- Tab 3 ----------
with tab3:
    scen_labels = {L['scen'][k][0]: k for k in E.SCENARIOS}
    scen = scen_labels[st.radio(L['scen_pick'], list(scen_labels), horizontal=True)]
    st.markdown(f'<p class="note">{L["scen"][scen][1]}</p>', unsafe_allow_html=True)
    with st.spinner('SciPy SLSQP…'):
        O = optimise(scen, rf, cap, seccap, A)
    tan, gmv, util, cl = O['tan'], O['gmv'], O['util'], O['cloud']
    ystar = (tan['e'] - O['rf']) / (A * tan['s'] ** 2)
    y = min(1.0, max(0.0, ystar))
    client = dict(e=O['rf'] + y * (tan['e'] - O['rf']), s=y * tan['s'])
    smax = max(cl.s.max(), max(p['s'] for p in O['pts'])) * 1.1
    f = go.Figure()
    f.add_scatter(x=cl.s * 100, y=cl.e * 100, mode='markers', name=L['cloud'], hoverinfo='skip',
                  marker=dict(size=4, color=cl.sh, colorscale='Viridis', showscale=True, colorbar=dict(title='Sharpe', len=0.6)))
    f.add_scatter(x=[p['s'] * 100 for p in O['pts']], y=[p['e'] * 100 for p in O['pts']], mode='lines', name=L['frontier'], line=dict(color='#f8fafc', width=3))
    f.add_scatter(x=[0, smax * 100], y=[O['rf'] * 100, (O['rf'] + tan['sh'] * smax) * 100], mode='lines', name='CAL', line=dict(color=ACC2, dash='dash'))
    f.add_scatter(x=[gmv['s'] * 100], y=[gmv['e'] * 100], mode='markers', name='GMVP', marker=dict(size=13, color='#a78bfa', symbol='diamond'))
    f.add_scatter(x=[tan['s'] * 100], y=[tan['e'] * 100], mode='markers', name='Tangency', marker=dict(size=17, color='#f43f5e', symbol='star'))
    f.add_scatter(x=[client['s'] * 100], y=[client['e'] * 100], mode='markers', name=f'Client Optimal (y = {pct(y, 0)})',
                  marker=dict(size=13, color=ACC, symbol='circle-open', line=dict(width=3)))
    f.add_scatter(x=np.sqrt(np.diag(O['cov'])) * 100, y=O['mu'] * 100, mode='markers+text', text=E.STOCKS, textposition='top center',
                  name=L['single'], marker=dict(size=7, color='#94a3b8'))
    st.plotly_chart(fig_layout(f, L['c_ef'](L['scen'][scen][0], f'{A:.1f}', round(cap * 100), round(seccap * 100)), height=520,
                               xaxis_title=L['x_sd'], yaxis_title=L['y_er'], xaxis_ticksuffix='%', yaxis_ticksuffix='%'), width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        html_table(L['th_ef'], [
            [L['ef_er'], pct(gmv['e']), pct(tan['e']), pct(client['e']), pct(util['e']), pct(est['bm_mu'])],
            [L['ef_sd'], pct(gmv['s']), pct(tan['s']), pct(client['s']), pct(util['s']), pct(est['bm_sig'])],
            ['Sharpe', num(gmv['sh']), num(tan['sh']), num(tan['sh'] if y > 0 else 0), num(util['sh']), num((est['bm_mu'] - rf) / est['bm_sig'])],
            [L['ef_mix'], '100% / 0%', '100% / 0%', f'{pct(y, 0)} / {pct(1 - y, 0)}', '100% / 0%', '100% / 0%'],
            [L['ef_y'], '', '', (pct(ystar, 0) + (L['ef_cap'] if ystar > 1 else ''), 'l'), '', ''],
        ])
    with c2:
        f = go.Figure()
        f.add_bar(x=E.STOCKS, y=tan['w'] * 100, name='Tangency', marker_color='#f43f5e')
        f.add_bar(x=E.STOCKS, y=gmv['w'] * 100, name='GMVP', marker_color='#a78bfa')
        f.add_bar(x=E.STOCKS, y=util['w'] * 100, name=f'Max U (A={A:.1f})', marker_color=ACC)
        st.plotly_chart(fig_layout(f, L['c_w'], barmode='group', yaxis_ticksuffix='%'), width='stretch')
    st.markdown(f'<p class="note">{L["note_ef"]}</p>', unsafe_allow_html=True)

st.markdown(f'<p class="note" style="margin-top:24px">{L["footer"]}</p>', unsafe_allow_html=True)
