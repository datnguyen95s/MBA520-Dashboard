"""Headless run of the Streamlit app (streamlit.testing.AppTest): both languages, every scenario, doc weights, infeasible caps."""
import time
from streamlit.testing.v1 import AppTest

t0 = time.time()
at = AppTest.from_file('app.py', default_timeout=120).run()
assert not at.exception, at.exception
print('first run', round(time.time() - t0, 1), 's; tabs', len(at.tabs), '; markdown blocks', len(at.markdown))
html = ' '.join(m.value for m in at.markdown)
for needle in ['Tangency', 'Vượt VN30', 'Kỳ 1', 'Brinson', '58.000']:
    print('  vi contains', needle, needle in html)
scen = [r for r in at.radio if r.label.startswith('Chọn')][0]
from i18n import T
for k in ['oil', 'fed', 'liq', 'base']:
    t = time.time(); scen.set_value(T['vi']['scen'][k][0]).run(); assert not at.exception, at.exception
    print('  scenario', k, round(time.time() - t, 2), 's', [m.value[:90] for m in at.markdown if 'note' in m.value][:1])
at = AppTest.from_file('app.py', default_timeout=120).run()
[r for r in at.radio if r.label.startswith('Ngôn')][0].set_value('🇬🇧 English').run(); assert not at.exception, at.exception
html = ' '.join(m.value for m in at.markdown)
for needle in ['Beat VN30', 'Review 1', 'Theoretical y*', '58,000']:
    print('  en contains', needle, needle in html)
at.selectbox[0].set_value('Sample weights from the draft').run(); assert not at.exception
print('  doc weights ok; cum line:', [s for s in html.split('<tr>') if 'Cumulative' in s][:1][0][:160] if 'Cumulative' in html else '')
at.slider[1].set_value(10).run(); at.slider[2].set_value(20).run()
print('  infeasible warning:', [w.value[:60] for w in at.warning])
print('total', round(time.time() - t0, 1), 's')
