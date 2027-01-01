"""Regenerate docs/index.html (the GitHub Pages site) from the sample tour. Run: PYTHONPATH=. python3 scripts/build_site.py"""
import json
from html import escape
from pathlib import Path

from oracle.carryover import CarryoverModel
from oracle.multitour import cyclic_sweep, rotation_sweep, shift_sweep
from oracle.changepoint import ChangePointModel
from oracle.shrunk import ShrunkRecencyModel
from oracle.probscore import probability_scores
from oracle.ranking import ranking_scores
from oracle.shortlist import shortlist_across_tours
from oracle.trend import TrendModel
from oracle.pooled import PooledCarryoverModel
from oracle.calendar_decay import CalendarRecencyModel, gapped_scores
from oracle.city import CityModel
from oracle.data import load_shows
from oracle.decision import SIZE_RULES, expected_f1_size, size_rule_backtest, threshold_size
from oracle.length import decayed_length
from oracle.calibrated_size import calibrated_vs_raw_f1
from oracle.significance import paired_bootstrap
from oracle.calibration import brier, probability_pairs, recalibrated_pairs, reliability
from oracle.ensemble import EnsembleModel
from oracle.errors import error_analysis
from oracle.explain import gather_evidence, TemplateExplainer
from oracle.evaluate import compare
from oracle.length import LENGTH_FORECASTERS, length_backtest
from oracle.learning_curve import learning_curve
from oracle.markov import MarkovModel
from oracle.model import SetlistModel
from oracle.multitour import calibrated_sizing_scores, compare_across_tours, sizing_scores, surprise_lifts, tour_scores
from oracle.position import DecayedPositionModel
from oracle.recency import RecencyModel
from oracle.pooled import PooledCarryoverModel
from oracle.analog import AnalogModel
from oracle.naive import LastKModel, LastShowModel
from oracle.selector import SelectedModel
from oracle.significance import compare_to_reference
from oracle.slots import SlotModel
from oracle.stacked import StackedModel
from oracle.surprise import RANKERS, recency_ranking, surprise_backtest
from oracle.trend import TrendModel
from oracle.tuning import TunedRecencyModel
from oracle.real import CREDIT, REAL_MODELS, load_real, real_backtest, typical_show

ROOT = Path(__file__).resolve().parent.parent
shows = load_shows(ROOT / "data/sample_tour.json")
model = MarkovModel().fit(shows)
res = compare(shows, {'Frequency': SetlistModel, 'Recency-weighted': RecencyModel, 'Recency + Markov order': MarkovModel, 'Per-slot (opener/closer)': SlotModel, 'Recency + city (k=3)': CityModel, 'Recency, auto-tuned decay': TunedRecencyModel, 'Recency + linear trend': TrendModel, 'Recency + carry-over (k=3)': CarryoverModel, 'Multi-timescale ensemble': EnsembleModel, 'Learned stacker (logistic)': StackedModel, 'Recency + decayed position order': DecayedPositionModel})
sig = compare_to_reference(shows, {'Recency-weighted': RecencyModel, 'Frequency': SetlistModel, 'Recency + Markov order': MarkovModel, 'Per-slot (opener/closer)': SlotModel, 'Recency + city (k=3)': CityModel, 'Recency, auto-tuned decay': TunedRecencyModel, 'Recency + linear trend': TrendModel, 'Recency + carry-over (k=3)': CarryoverModel, 'Multi-timescale ensemble': EnsembleModel, 'Learned stacker (logistic)': StackedModel}, 'Recency-weighted')
sig_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['diff']*100:+.1f}</td><td>{r['lo']*100:+.1f} to {r['hi']*100:+.1f}</td><td>{'yes' if r['significant'] else 'no'}</td></tr>" for n, r in sig.items())
_mt = compare_across_tours(tour_scores({'Recency-weighted': RecencyModel, 'Frequency': SetlistModel, 'Recency + city (k=3)': CityModel, 'Recency, auto-tuned decay': TunedRecencyModel, 'Recency + linear trend': TrendModel, 'Recency + carry-over (k=3)': CarryoverModel, 'Multi-timescale ensemble': EnsembleModel, 'Learned stacker (logistic)': StackedModel}, range(100, 140)), 'Recency-weighted')
mt_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['diff']*100:+.2f}</td><td>{r['lo']*100:+.2f} to {r['hi']*100:+.2f}</td><td>{r['win_rate']:.0%}</td></tr>" for n, r in _mt.items())
_rot = rotation_sweep({'Recency-weighted': RecencyModel, 'Frequency': SetlistModel, 'Carry-over (k=3)': CarryoverModel, 'Auto-selected (recency or carry-over)': SelectedModel, 'Pooled carry-over': PooledCarryoverModel}, [0, 0.5, 0.8, 1.0], range(200, 240), 'Recency-weighted')
rot_rows = ''.join(f"<tr><td>{rest:g}</td><td>{v['reference_mean']:.1%}</td>" + ''.join(f"<td>{v['models'][n]['diff']*100:+.1f} ({v['models'][n]['lo']*100:+.1f} to {v['models'][n]['hi']*100:+.1f})</td>" for n in ('Frequency', 'Carry-over (k=3)', 'Auto-selected (recency or carry-over)', 'Pooled carry-over')) + "</tr>" for rest, v in _rot.items())
_cyc = {p: cyclic_sweep({'Recency-weighted': RecencyModel, 'Analog (similar-show successors)': AnalogModel}, [0, 0.1, 0.3], range(300, 340), 'Recency-weighted', period=p) for p in (2, 3, 4)}
cyc_rows = ''.join(f"<tr><td>{p}</td><td>{nz:g}</td><td>{v['reference_mean']:.1%}</td><td>{v['models']['Analog (similar-show successors)']['diff']*100:+.1f} ({v['models']['Analog (similar-show successors)']['lo']*100:+.1f} to {v['models']['Analog (similar-show successors)']['hi']*100:+.1f})</td><td>{v['models']['Analog (similar-show successors)']['win_rate']:.0%}</td></tr>" for p, sw in _cyc.items() for nz, v in sw.items())
_NV = {'Recency-weighted': RecencyModel, 'Repeat last show': LastShowModel, 'Last 5 shows': LastKModel, 'Frequency': SetlistModel}
_nv_names = ('Frequency', 'Repeat last show', 'Last 5 shows')
_nv_regimes = [('Drift tours (drift 0.7)', compare_across_tours(tour_scores(_NV, range(100, 140), drift=0.7), 'Recency-weighted'), None),
               ('Stationary tours (drift 0)', compare_across_tours(tour_scores(_NV, range(100, 140), drift=0.0), 'Recency-weighted'), None)]
_nv_rows_src = list(_nv_regimes)
for _rest, _v in rotation_sweep(_NV, [0.8, 1.0], range(200, 240), 'Recency-weighted').items():
    _nv_rows_src.append((f'Rotating tours (rest {_rest:g})', _v['models'], None))
for _nz, _v in cyclic_sweep(_NV, [0, 0.3], range(300, 340), 'Recency-weighted', period=3).items():
    _nv_rows_src.append((f'Cyclic tours (period 3, noise {_nz:g})', _v['models'], None))
nv_rows = ''.join(f"<tr><td>{escape(lbl)}</td>" + ''.join(f"<td>{m[n]['diff']*100:+.1f} ({m[n]['lo']*100:+.1f} to {m[n]['hi']*100:+.1f})</td>" for n in _nv_names) + "</tr>" for lbl, m, _ in _nv_rows_src)
_sh = shift_sweep({'Recency-weighted': RecencyModel, 'Frequency': SetlistModel, 'Recency, auto-tuned decay': TunedRecencyModel, 'Change-point recency': ChangePointModel}, [12, 18, 24], range(400, 440), 'Recency-weighted')
sh_rows = ''.join(f"<tr><td>show {k}</td><td>{v['reference_mean']:.1%}</td>" + ''.join(f"<td>{v['models'][n]['diff']*100:+.1f} ({v['models'][n]['lo']*100:+.1f} to {v['models'][n]['hi']*100:+.1f})</td>" for n in ('Frequency', 'Recency, auto-tuned decay', 'Change-point recency')) + "</tr>" for k, v in _sh.items())
_SHR = {'Recency-weighted': RecencyModel, 'Shrunk s=1': lambda: ShrunkRecencyModel(strength=1), 'Shrunk s=2': lambda: ShrunkRecencyModel(strength=2), 'Shrunk s=5': lambda: ShrunkRecencyModel(strength=5)}
_shr_names = [n for n in _SHR if n != 'Recency-weighted']
_shr_src = [('Drift 0.7', compare_across_tours(tour_scores(_SHR, range(500, 540), drift=0.7), 'Recency-weighted'))]
_shr_src.append(('Stationary', compare_across_tours(tour_scores(_SHR, range(500, 540), drift=0.0), 'Recency-weighted')))
for _rest, _v in rotation_sweep(_SHR, [0.8], range(200, 240), 'Recency-weighted').items():
    _shr_src.append((f'Rotating tours (rest {_rest:g})', _v['models']))
shr_rows = ''.join(f"<tr><td>{escape(lbl)}</td>" + ''.join(f"<td>{m[n]['diff']*100:+.2f} ({m[n]['lo']*100:+.2f} to {m[n]['hi']*100:+.2f})</td>" for n in _shr_names) + "</tr>" for lbl, m in _shr_src)
_CAL = {'Recency-weighted': RecencyModel, 'Calendar half-life 2d': lambda: CalendarRecencyModel(2), 'Calendar half-life 4d': lambda: CalendarRecencyModel(4), 'Calendar half-life 8d': lambda: CalendarRecencyModel(8), 'Frequency': SetlistModel}
_cal_names = [n for n in _CAL if n != 'Recency-weighted']
_cal_src = []
for _clock, _bp in (('day', 0.3), ('day', 0.6), ('show', 0.3), ('show', 0.6)):
    _cal_src.append((f"Drift follows {'calendar days' if _clock == 'day' else 'show count'}, {int(_bp * 100)}% of gaps are breaks", compare_across_tours(gapped_scores(_CAL, range(600, 640), _clock, _bp), 'Recency-weighted')))
cal_rows = ''.join(f"<tr><td>{escape(lbl)}</td>" + ''.join(f"<td>{m[n]['diff']*100:+.2f} ({m[n]['lo']*100:+.2f} to {m[n]['hi']*100:+.2f})</td>" for n in _cal_names) + "</tr>" for lbl, m in _cal_src)
_PQ = {'Recency-weighted': RecencyModel, 'Frequency (decay 1)': lambda: RecencyModel(1.0), 'Decay 0.7': lambda: RecencyModel(0.7), 'Decay 0.95': lambda: RecencyModel(0.95), 'Shrunk s=2': lambda: ShrunkRecencyModel(strength=2), 'Ensemble': EnsembleModel, 'Carry-over': CarryoverModel, 'Linear trend': TrendModel, 'Pooled carry-over': PooledCarryoverModel}
_pq_names = [n for n in _PQ if n != 'Recency-weighted']
_pq_src = []
for _d in (0.7, 0.0):
    for _m, _ml in (('brier', 'Brier'), ('log_loss', 'Log loss')):
        _sc = probability_scores(_PQ, range(700, 740), _m, drift=_d)
        _pq_src.append((f"{'Drift 0.7' if _d else 'Stationary'}, {_ml}", sum(_sc['Recency-weighted']) / 40, compare_across_tours(_sc, 'Recency-weighted')))
pq_rows = ''.join(f"<tr><td>{escape(lbl)}</td><td>{ref:.3f}</td>" + ''.join(f"<td>{m[n]['diff']*1000:+.1f}</td>" for n in _pq_names) + "</tr>" for lbl, ref, m in _pq_src)
_rk_src = []
for _d in (0.7, 0.0):
    for _m, _ml in (('ap', 'Average precision'), ('auc', 'ROC AUC')):
        _sc = ranking_scores(_PQ, range(700, 740), _m, drift=_d)
        _rk_src.append((f"{'Drift 0.7' if _d else 'Stationary'}, {_ml}", sum(_sc['Recency-weighted']) / 40, compare_across_tours(_sc, 'Recency-weighted')))
rk_rows = ''.join(f"<tr><td>{escape(lbl)}</td><td>{ref:.3f}</td>" + ''.join(f"<td>{m[n]['diff']*100:+.2f}</td>" for n in _pq_names) + "</tr>" for lbl, ref, m in _rk_src)
_sl_mean = lambda x: sum(x) / len(x)
sh_rows = ''.join(f"<tr><td>{'Drift 0.7' if _d else 'Stationary'}</td><td>{_t:.0%}</td><td>{_sl_mean(_v['recall']):.1%}</td><td>{_sl_mean(_v['size']):.1f}</td><td>{_sl_mean(_v['topk_recall']):.1%}</td></tr>" for _d in (0.7, 0.0) for _t, _v in shortlist_across_tours(RecencyModel, [0.8, 0.9, 0.95], range(800, 840), drift=_d).items())
_LC_B = [(2, 4), (5, 9), (10, 19), (20, 35)]
_LC_M = {'Frequency': SetlistModel, 'Recency-weighted': RecencyModel, 'Last 5 shows': LastKModel, 'Repeat last show': LastShowModel}
lc_rows = ''.join(f"<tr><td>{'Drift 0.7' if _d else 'Stationary'}</td><td>{escape(n)}</td>" + ''.join(f"<td>{x:.1%}</td>" for x in v) + "</tr>" for _d in (0.7, 0.0) for n, v in learning_curve(_LC_M, range(100, 140), _LC_B, drift=_d).items())
pairs = list(probability_pairs(shows))
br = brier(pairs)
rel = reliability(pairs)
raw_cv, cal_cv = recalibrated_pairs(shows)
br_raw, br_cal = brier(raw_cv), brier(cal_cv)
len_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['mae']:.2f}</td><td>{r['bias']:+.2f}</td><td>{r['f1']:.1%}</td></tr>" for n, r in ((n, length_backtest(shows, f)) for n, f in LENGTH_FORECASTERS.items()))
_sz_fns = {'Decayed length': lambda h, m: round(decayed_length(h)), 'Expected-F1 optimal': lambda h, m: expected_f1_size(m.prob), 'Threshold 0.4': lambda h, m: threshold_size(m.prob, 0.4), 'Threshold 0.5': lambda h, m: threshold_size(m.prob, 0.5)}
_sz = {d: compare_across_tours(sizing_scores(_sz_fns, range(100, 140), drift=d), 'Decayed length') for d in (0.7, 0.0)}
sz_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{_sz[0.7][n]['diff']*100:+.2f} ({_sz[0.7][n]['lo']*100:+.2f} to {_sz[0.7][n]['hi']*100:+.2f})</td><td>{_sz[0.7][n]['win_rate']:.0%}</td></tr>" for n in _sz[0.7])
size_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['precision']:.1%}</td><td>{r['recall']:.1%}</td><td>{r['f1']:.1%}</td><td>{r['bias']:+.1f}</td></tr>" for n, r in ((n, size_rule_backtest(shows, f)) for n, f in SIZE_RULES.items()))
_cs = calibrated_vs_raw_f1(shows)
_csb = paired_bootstrap(_cs['cal_f1'], _cs['raw_f1'])
_m = lambda x: sum(x) / len(x)
calsize_txt = (f"Expected-F1 sizing on raw probabilities: F1 {_m(_cs['raw_f1']):.1%} (size bias {_cs['raw_bias']:+.1f}); on isotonic-recalibrated probabilities: F1 {_m(_cs['cal_f1']):.1%} (size bias {_cs['cal_bias']:+.1f}), {_cs['n']} shows. "
               f"Paired difference {_csb['diff']*100:+.1f} points, 95% interval {_csb['lo']*100:+.1f} to {_csb['hi']*100:+.1f}: not distinguishable from zero.")
_cm = calibrated_sizing_scores(range(100, 140))
_cmc = compare_across_tours({'Raw': _cm['Raw'], 'Recalibrated': _cm['Recalibrated']}, 'Raw')['Recalibrated']
calsize_txt += (f" Across 40 other synthetic tours: raw F1 {_m(_cm['Raw']):.1%}, recalibrated {_m(_cm['Recalibrated']):.1%}, difference {_cmc['diff']*100:+.2f} points "
                f"(95% interval {_cmc['lo']*100:+.2f} to {_cmc['hi']*100:+.2f}), recalibrated wins {_cmc['win_rate']:.0%} of tours: a tie at best.")
ea = error_analysis(shows, RecencyModel)
miss_rows = ''.join(f"<tr><td>{escape(s)}</td><td>{n}</td></tr>" for s, n in ea['most_missed'])
spur_rows = ''.join(f"<tr><td>{escape(s)}</td><td>{n}</td></tr>" for s, n in ea['most_spurious'])
cmp_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['overlap']:.0%}</td><td>{r['order']:.0%}</td></tr>" for n, r in res.items())
rel_rows = ''.join(f"<tr><td>{b['bin']}</td><td>{b['predicted']:.0%}</td><td>{b['observed']:.0%}</td><td>{b['n']}</td></tr>" for b in rel)

setlist = "".join(f"<li>{escape(s)}</li>" for s in model.predict())
_sl = compare_across_tours(surprise_lifts(RANKERS, range(100, 140)), 'Random pick')
sl_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['diff']*100:+.2f} ({r['lo']*100:+.2f} to {r['hi']*100:+.2f})</td><td>{r['win_rate']:.0%}</td></tr>" for n, r in _sl.items())
surprise = "".join(f"<li>{escape(s)}</li>" for s in recency_ranking(shows, 0.05, 0.5)[:5])
sur_rows = ''.join(f"<tr><td>{escape(n)}</td><td>{r['precision']:.0%}</td><td>{r['base_rate']:.0%}</td></tr>" for n, r in ((n, surprise_backtest(shows, f)) for n, f in RANKERS.items()))
why_rows = ''.join(f"<tr><td>{escape(e.song)}</td><td>{e.probability:.0%}</td><td>{escape(TemplateExplainer().explain(e).split(': ', 1)[1])}</td></tr>" for e in gather_evidence(shows, model.predict()))
rows = "".join(
    f'<tr><td>{escape(s.song)}</td><td><div class="bar"><span style="width:{s.play_rate*100:.0f}%"></span></div></td>'
    f"<td>{s.play_rate:.0%}</td><td>{s.mean_pos:.2f}</td></tr>"
    for s in sorted(model.stats.values(), key=lambda s: -s.play_rate)
)

_js = (ROOT / "oracle/explorer.js").read_text()
_shows_json = json.dumps([{"date": s.date, "city": s.city, "songs": list(s.songs)} for s in shows])
explorer = """<h2>Try it: predict any show, or your own tour</h2><div class="card"><p style="margin-top:0">Pick a show and a decay. The recency model sees only the shows before it and predicts that night's setlist; the actual setlist is shown alongside (hit = predicted and played, miss = played but not predicted, extra = predicted but not played). Runs in your browser; the logic is a port of the Python model and is tested against it. You can also load your own tour: nothing is uploaded anywhere, the file is read locally.</p>
<label>Predict show <b id="ex-n"></b> <input id="ex-show" type="range" min="3" max="%d" value="%d" style="width:60%%"></label><br>
<label>Decay <b id="ex-d"></b> <input id="ex-decay" type="range" min="0.5" max="1" step="0.05" value="0.85" style="width:60%%"></label>
<p id="ex-info" class="note"></p><p id="ex-bt" class="note"></p><div class="grid"><div><b>Predicted</b><ol id="ex-pred"></ol></div><div><b id="ex-ah">Actual</b><ol id="ex-act"></ol></div></div>
<p class="note" id="ex-src">Synthetic tour. Show 1 is the first; the first 3 shows are history only.</p>
<details style="margin-top:12px"><summary><b>Use your own tour</b></summary>
<p class="note">JSON list of shows, oldest or newest first (sorted by date if every show has one): <code>[{"date": "2026-03-01", "city": "Austin", "songs": ["Song A", "Song B"]}, ...]</code>. At least 5 shows. <code>date</code> and <code>city</code> are optional. The slider's last position predicts the next, unplayed show.</p>
<input type="file" id="ex-file" accept=".json,application/json"><br>
<textarea id="ex-text" rows="5" style="width:100%%;margin-top:8px" placeholder="...or paste JSON here"></textarea><br>
<button id="ex-load" type="button">Use this tour</button> <button id="ex-reset" type="button">Back to the demo tour</button>
<p id="ex-err" class="note" style="color:#b91c1c"></p></details></div>
<script>""" % (len(shows) - 1, len(shows) - 1) + _js + """
const DEMO=""" + _shows_json + """;
let SHOWS=DEMO,CUSTOM=false;
const $=id=>document.getElementById(id);
function render(){const n=Math.min(+$('ex-show').value,SHOWS.length-(CUSTOM?0:1)),d=+$('ex-decay').value,next=n>=SHOWS.length;
$('ex-n').textContent=next?'next (after all '+SHOWS.length+')':(n+1)+' of '+SHOWS.length;$('ex-d').textContent=d.toFixed(2);
const r=recencyPredict(SHOWS,n,d),act=next?[]:SHOWS[n].songs,pred=new Set(r.setlist),actual=new Set(act);
const hits=r.setlist.filter(s=>actual.has(s)).length;
$('ex-info').textContent=next?'Predicted setlist for the next show, from all '+SHOWS.length+' shows.':SHOWS[n].date+(SHOWS[n].city?' in '+SHOWS[n].city:'')+': '+hits+' of '+act.length+' played songs recovered ('+Math.round(100*hits/act.length)+'%), '+(r.setlist.length-hits)+' extra.';
const bt=backtestRecency(SHOWS,d);$('ex-bt').textContent=bt?'Whole-tour backtest at this decay: '+Math.round(100*bt.overlap)+'% of songs recovered over '+bt.scored+' shows (set length given).':'Too few shows for a backtest.';
$('ex-ah').textContent=next?'Actual (not played yet)':'Actual';
const li=(t,c)=>{const e=document.createElement('li');e.textContent=t;if(c)e.style.color=c;return e};
const P=$('ex-pred'),A=$('ex-act');P.replaceChildren();A.replaceChildren();
r.setlist.forEach(s=>P.append(li(s+(next?'':actual.has(s)?' (hit)':' (extra)'),next||actual.has(s)?'':'#b45309')));
act.forEach(s=>A.append(li(s+(pred.has(s)?'':' (miss)'),pred.has(s)?'':'#b91c1c')));}
function setTour(shows,custom){SHOWS=shows;CUSTOM=custom;const sl=$('ex-show');sl.max=custom?shows.length:shows.length-1;sl.value=sl.max;
$('ex-src').textContent=custom?'Your tour ('+shows.length+' shows), processed in this page only.':'Synthetic tour. Show 1 is the first; the first 3 shows are history only.';render();}
function loadText(t){try{setTour(parseTour(t),true);$('ex-err').textContent='';}catch(e){$('ex-err').textContent=e.message;}}
$('ex-show').oninput=render;$('ex-decay').oninput=render;
$('ex-load').onclick=()=>loadText($('ex-text').value);
$('ex-reset').onclick=()=>{$('ex-err').textContent='';setTour(DEMO,false);};
$('ex-file').onchange=e=>{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{$('ex-text').value=rd.result;loadText(rd.result);};rd.readAsText(f);};
render();</script>"""
# ---- real tour (The 1975, saved from setlist.fm) ----
real = load_real(ROOT / "data/real/the_1975.json")
real_shows = real["shows"]
real_rows_src = real_backtest(real_shows)
_TUNED = "Recent shows count more (decay chosen from past shows only)"
ex = typical_show(real_shows, REAL_MODELS[_TUNED])
_by = {r["model"]: r for r in real_rows_src}
_ex_pred = ''.join(f"<li>{'&#10003;' if h else '&#10007;'} {escape(s)} <span class=\"note\">{'played' if h else 'not played'}</span></li>" for s, h in ex["predicted"])
_ex_act = ''.join(f"<li>{'&#10003;' if h else '&#10007;'} {escape(s)} <span class=\"note\">{'we had it' if h else 'we missed it'}</span></li>" for s, h in ex["actual"])
_short = {"Repeat the last show": "Repeat the last show", _TUNED: "Recent shows count more", "Songs played most in the last 5 shows": "Songs played most in the last 5 shows", "Recent shows count more (fixed decay)": "Recent shows count more (fixed speed)", "Most played over the whole tour so far": "Most played over the whole tour so far"}
top_rows = ''.join(f"<tr><td>{escape(lbl)}</td><td>{_by[k]['overlap']:.1%}</td></tr>" for k, lbl in _short.items())
full_rows = ''.join(f"<tr><td>{escape(r['model'])}</td><td>{r['overlap']:.1%}</td>" + ("<td>(reference)</td><td></td>" if 'diff' not in r else f"<td>{r['diff']*100:+.1f} ({r['lo']*100:+.1f} to {r['hi']*100:+.1f})</td><td>{'yes' if r['significant'] else 'no'}</td>") + "</tr>" for r in real_rows_src)
_n_scored = real_rows_src[0]["shows_scored"]
_ex_n = len(ex["actual"])
# second real artist: Harry Styles
hs = load_real(ROOT / "data/real/harry_styles.json")
hs_shows = hs["shows"]
hs_rows = real_backtest(hs_shows)
_hs_by = {r["model"]: r for r in hs_rows}
# third real artist: Sabrina Carpenter
sc = load_real(ROOT / "data/real/sabrina_carpenter.json")
sc_shows = sc["shows"]
sc_rows = real_backtest(sc_shows)
_sc_by = {r["model"]: r for r in sc_rows}
_sc_long = sum(len(s.songs) for s in sc_shows) / len(sc_shows)
cmp_rows = ''.join(
    f"<tr><td>{escape(r['model'])}</td><td>{_by[r['model']]['overlap']:.1%}</td><td>{r['overlap']:.1%}</td><td>{_sc_by[r['model']]['overlap']:.1%}</td></tr>" for r in hs_rows)
_hs_long = sum(len(s.songs) for s in hs_shows) / len(hs_shows)
_t_long = sum(len(s.songs) for s in real_shows) / len(real_shows)

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Concert Setlist Oracle</title><style>
:root{{--bg:#fbf8f3;--fg:#1d1b19;--mut:#6b655d;--acc:#c2410c;--card:#fff;--line:#e8e1d6}}
@media(prefers-color-scheme:dark){{:root{{--bg:#16130f;--fg:#f3ede4;--mut:#a39a8c;--acc:#fb923c;--card:#1f1b16;--line:#33291f}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}}
main{{max-width:880px;margin:0 auto;padding:40px 16px 72px}}h1{{font-size:2.2rem;margin:0 0 6px}}h2{{margin:36px 0 12px}}h3{{margin:0 0 8px;font-size:1rem}}
.lede{{color:var(--mut);max-width:60ch}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
@media(max-width:640px){{.grid{{grid-template-columns:1fr}}}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 22px}}
ol,ul{{margin:0;padding-left:22px}}li{{padding:2px 0}}.stat{{font-size:2.4rem;font-weight:700;color:var(--acc)}}
table{{width:100%;border-collapse:collapse;font-size:.92rem}}td,th{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}}
.bar{{height:8px;background:var(--line);border-radius:4px;min-width:120px}}.bar span{{display:block;height:100%;background:var(--acc);border-radius:4px}}
a{{color:var(--acc)}}.note{{color:var(--mut);font-size:.88rem}}</style></head><body><main>
<h1>Can you predict tonight's setlist?</h1>
<p class="lede">Can you predict what The 1975 will play tonight from the shows before it? We tested that on a real tour: {len(real_shows)} shows of <em>{escape(real['tour'])}</em>, {real_shows[0].date} to {real_shows[-1].date}.</p>
<div class="card"><h2 style="margin-top:0">One real show: {escape(ex['city'])}, {ex['date']}</h2>
<p style="margin-top:0">We pretended it was the afternoon of the show and gave the program only the earlier shows of the tour. It picked the {_ex_n} songs it thought most likely (the real show had {_ex_n}). Then we compared with what the band actually played. This is a typical night for the program, not the best or the worst: it matched {ex['overlap']:.0%} of the songs.</p>
<div class="grid"><div><h3>What we predicted</h3><ol>{_ex_pred}</ol></div><div><h3>What was actually played</h3><ol>{_ex_act}</ol></div></div></div>
<h2>How well does it work?</h2>
<p>Pretty well, but not better than a simple trick. Over the {_n_scored} shows we could test (the first 5 are used only as history), the program had on average {_by[_TUNED]['overlap']:.0%} of each night's songs on its list. "Songs recovered" means: of the songs the band really played, the share we had on our list. Just repeating the previous night's setlist scores {_by['Repeat the last show']['overlap']:.0%}, which is as good, within the noise. The 1975 play almost the same show every night, so the real news is how little there is to predict: the few songs that change are the hard part. Counting every show of the tour equally is clearly worse ({_by['Most played over the whole tour so far']['overlap']:.0%}), probably because the set drifts a little over the months, so older shows are a worse guide.</p>
<div class="card"><table><tr><th>Method</th><th>Songs recovered</th></tr>{top_rows}</table></div>
<p class="note">Data: {CREDIT} (<a href="https://www.setlist.fm">setlist.fm</a>), fetched {real['date_fetched']}; shows with fewer than 20 songs (festival slots, incomplete lists) were left out. <a href="https://github.com/kavya-3008/concert-setlist-oracle">Source on GitHub</a>.</p>
<h2>All methods tried on the real tour</h2><div class="card"><table><tr><th>Method</th><th>Songs recovered</th><th>Difference from repeating the last show, in points (95% range)</th><th>Clearly different?</th></tr>{full_rows}</table>
<p class="note">"95% range" is a bootstrap over the shows: if it includes 0, the gap could be luck. Adding song-to-song order did not change which songs were picked, so it ties the plain recency method on songs recovered.</p></div>
<h2>Two more real tours: Harry Styles and Sabrina Carpenter</h2>
<p>To check the result is not just about one band, we ran the same test on Harry Styles' <em>{escape(hs['tour'])}</em>: {len(hs_shows)} shows, {hs_shows[0].date} to {hs_shows[-1].date}, about {_hs_long:.0f} songs a night (The 1975: about {_t_long:.0f}). Same rules: each show is predicted from only the earlier ones. Songs recovered is the share of the songs really played that were on our list.</p>
<div class="card"><table><tr><th>Method</th><th>The 1975</th><th>Harry Styles</th><th>Sabrina Carpenter</th></tr>{cmp_rows}</table></div>
<p>Both tours are very repetitive, so everything that looks at recent shows scores above 94%. Two findings carry over: counting every show of the tour equally is clearly the worst ({_hs_by['Most played over the whole tour so far']['overlap']:.0%} for Harry Styles), and blending old shows in with a learned weighting or a fixed speed does not beat simpler ideas. One finding changes: on The 1975 nothing beat repeating the last show, but on Harry Styles the decay chosen from past shows ({_hs_by[_TUNED]['overlap']:.1%} vs {_hs_by['Repeat the last show']['overlap']:.1%}) and the "plus last night's songs" idea ({_hs_by["Recent shows count more, plus last night's songs"]['overlap']:.1%}) edge it out by under one point. That gap is small, with a 95% range that only just clears zero, over a single tour, so treat it as a hint, not a rule. Harry Styles' list was cleaned to shows with at least 16 songs, since his full shows run 17 to 21 songs. Data: {CREDIT} (<a href="https://www.setlist.fm">setlist.fm</a>), fetched {hs['date_fetched']}.</p>
<p>Third tour: Sabrina Carpenter's <em>{escape(sc['tour'])}</em>, {len(sc_shows)} shows, {sc_shows[0].date} to {sc_shows[-1].date}, about {_sc_long:.0f} songs a night (shows with at least 19 songs kept). It looks like the other two: repeating the last show recovers {_sc_by['Repeat the last show']['overlap']:.1%} of the songs and the decay chosen from past shows {_sc_by[_TUNED]['overlap']:.1%}, which is a tie (the range for the difference includes zero). The "plus last night's songs" idea is nominally highest ({_sc_by["Recent shows count more, plus last night's songs"]['overlap']:.1%}) but not clearly better either. Counting the whole tour equally is again clearly worst ({_sc_by['Most played over the whole tour so far']['overlap']:.1%}). Data: {CREDIT} (<a href="https://www.setlist.fm">setlist.fm</a>), fetched {sc['date_fetched']}.</p>
<h2>Experiments on a made-up band (synthetic data)</h2>
<p class="note">Everything below uses a <strong>synthetic</strong> tour by a fictional band ({len(shows)} shows) or randomly generated tours, built to test ideas offline. It is not real data and the numbers here should not be read as how the models do on real tours. The real-tour results are above.</p>
<div class="grid"><div class="card"><h2 style="margin-top:0">Predicted setlist (synthetic band)</h2><ol>{setlist}</ol></div>
<div><div class="card"><h2 style="margin-top:0">Surprise candidates (synthetic band)</h2><ul>{surprise}</ul></div>
<div class="card" style="margin-top:16px"><h2 style="margin-top:0">Best backtest (synthetic)</h2><div class="stat">{max(r['overlap'] for r in res.values()):.0%}</div>
<p class="note" style="margin:0">of each synthetic setlist recovered, predicting every show from only the shows before it.</p></div></div></div>
<h2>Why these picks?</h2><div class="card"><table><tr><th>Song</th><th>Chance</th><th>Evidence</th></tr>{why_rows}</table>
<p class="note">Written from the tour's own counts. An optional Gemini explainer can rephrase the same evidence when a key is set; it is not used on this page.</p></div>
{explorer}
<h2>Model comparison</h2><div class="card"><table><tr><th>Model</th><th>Songs recovered</th><th>Order accuracy</th></tr>{cmp_rows}</table>
<p class="note">Order accuracy: of the songs both lists share, how many pairs are in the right relative order. Markov ordering does worse here because mid-set order in this synthetic tour is random; real tours should differ.</p></div>
<h2>Is any model really better than recency?</h2><div class="card"><table><tr><th>Model vs recency</th><th>Mean diff (points)</th><th>95% interval</th><th>Distinguishable from 0?</th></tr>{sig_rows}</table>
<p class="note">Paired bootstrap over the held-out shows (2000 resamples). Only the frequency baseline is reliably worse; every other model is within noise of recency (the Markov and per-slot models pick the same songs, so their difference is exactly 0).</p></div>
<h2>Does it hold on 40 other synthetic tours?</h2><div class="card"><p style="margin-top:0">The table above rests on one 36-show tour. Here every model is backtested on 40 independent synthetic tours (different seeds, same drift) and compared with recency tour by tour; the interval resamples tours. Every alternative is slightly but reliably worse than plain recency.</p><table><tr><th>Model vs recency</th><th>Mean diff (points)</th><th>95% interval</th><th>Tours it wins</th></tr>{mt_rows}</table>
<p class="note">All tours are synthetic. Results describe this generator, not real concerts.</p></div>
<h2>When does carry-over matter? A band that rests songs</h2><div class="card"><p style="margin-top:0">The sample tour has no night-to-night memory, so the carry-over model could not shine. Here the synthetic generator is changed so that a rotating song played last night is down-weighted by the rest strength (0 = no memory, 1 = never repeated back to back). 40 tours per row, difference in song overlap versus recency in points, with a 95% interval over tours.</p><table><tr><th>Rest strength</th><th>Recency overlap</th><th>Frequency vs recency</th><th>Carry-over vs recency</th><th>Auto-selected vs recency</th><th>Pooled carry-over vs recency</th></tr>{rot_rows}</table>
<p class="note">Synthetic tours only. Real bands may rest songs, repeat them in runs, or neither; this shows when the carry-over idea would pay off, not that it does.</p></div>
<h2>How long will the show be?</h2><div class="card"><table><tr><th>Length forecast</th><th>Avg error (songs)</th><th>Bias</th><th>F1 of predicted set</th></tr>{len_rows}</table>
<p class="note">Other tables are told the true set length; here the length is forecast first. Recent-weighted forecasts track the synthetic tour's growing sets; the overall mean runs short.</p></div>
<h2>Choosing the set size by expected F1</h2><div class="card"><table><tr><th>Size rule</th><th>Precision</th><th>Recall</th><th>F1</th><th>Avg size bias</th></tr>{size_rows}</table><p>Across 40 other synthetic tours (F1, difference vs the decayed-length pipeline, 95% interval over tours):</p><table><tr><th>Size rule</th><th>Mean diff (points)</th><th>Tours it wins</th></tr>{sz_rows}</table>
<p class="note">No length forecast: songs are ranked by recency probability and the count that maximises expected F1 is taken. It over-predicts by about 2.6 songs and wins on F1 because recall gains outweigh the precision loss. Synthetic tour; compare with the length-forecast table above (best F1 75.5%).</p><p class="note">Recalibrated sizing: {calsize_txt}</p></div>
<h2>Does the tour repeat a cycle? An analog model</h2><div class="card"><p style="margin-top:0">The analog model finds earlier shows similar to the latest one and predicts what followed them, blended 50/50 with recency. Test tours here cycle through a few setlist templates (A, B, C, A, ...) with a share of songs swapped at random (noise). 40 synthetic tours per row; difference vs recency in overlap points with a 95% interval over tours.</p><table><tr><th>Cycle length</th><th>Noise</th><th>Recency overlap</th><th>Analog vs recency</th><th>Tours won</th></tr>{cyc_rows}</table>
<p class="note">Synthetic by construction: the generator has the cycle the model looks for. On the drift tours and the sample tour the analog model ties recency (about 0 points), so it costs nothing when there is no cycle.</p></div>
<h2>Do we beat copying recent shows? Naive baselines</h2><div class="card"><p style="margin-top:0">Two floors: repeat the previous show, or take the songs most common in the last 5 shows (an unweighted window). Difference in song overlap versus the recency model, in points, with a 95% interval over 40 synthetic tours per row.</p><table><tr><th>Regime</th><th>Frequency</th><th>Repeat last show</th><th>Last 5 shows</th></tr>{nv_rows}</table>
<p class="note">Repeating the last show is always worse or no better than recency, so the statistical models are earning their keep. The plain last-5 window, though, comes within about half a point of recency on drift and stationary tours, and beats it by 2.6 to 6.8 points on rotating tours (where recency's longer memory dilutes the rest effect). Synthetic tours only.</p></div>
<h2>What if the band overhauls the set? Change-point recency</h2><div class="card"><p style="margin-top:0">Synthetic tours where the setlist pool switches abruptly at one show (a new tour leg; the two pools share 2 of 8 songs). Change-point recency restarts its history when two shows in a row overlap its prediction by under 60%. Difference vs plain recency in overlap points, 95% interval over 40 tours.</p><table><tr><th>Overhaul at</th><th>Recency overlap</th><th>Frequency</th><th>Auto-tuned decay</th><th>Change-point</th></tr>{sh_rows}</table>
<p class="note">Synthetic by construction. Change-point restarts win on every tour, but auto-tuned decay gets most of the same gain without detecting anything (it simply picks a faster decay), so the extra is about 0.4 points. On drift and stationary tours change-point ties recency (never worse than 0.1 points).</p></div>
<h2>Real tours have days off: decay by calendar days?</h2><div class="card"><p style="margin-top:0">Recency counts shows, so a three-week break costs nothing. The calendar model halves a show's weight every h days instead. Tested on synthetic tours with irregular dates (1-day gaps, or 2-14 day breaks), where setlist drift follows either the calendar or the show count. Difference vs show-count recency in overlap points, 95% interval over 40 tours per row.</p><table><tr><th>Regime</th><th>2 days</th><th>4 days</th><th>8 days</th><th>Frequency</th></tr>{cal_rows}</table>
<p class="note">A tie at best. Even when drift is built to follow the calendar, the best half-life (8 days) is +0.3 points with an interval that touches zero, a 2-day half-life is reliably worse (-0.4 to -0.7 in three of four rows), and when drift follows the show count the calendar clock never wins. All of them stay about 3 to 4 points above frequency. The generator's drift is gradual and the models average over several shows, so the clock matters little here; real tours, where a break may come with an actual setlist change, remain untested.</p></div>
<h2>Is recency too noisy? Shrinking toward the all-time rate</h2><div class="card"><p style="margin-top:0">Decayed weights leave an effective sample of only about 7 shows per song. The shrunk model adds s pseudo-shows played at the song's all-time rate (s=0 is plain recency). Difference vs recency in overlap points, 95% interval over 40 synthetic tours per row.</p><table><tr><th>Regime</th><th>s=1</th><th>s=2</th><th>s=5</th></tr>{shr_rows}</table>
<p class="note">A negative result where it matters: on tours that drift, shrinkage only hurts, more so the stronger it is (-0.2 to -0.7 points), because the all-time rate is exactly the stale information drift makes misleading. It helps only on rotating tours, where recency's memory is diluted. Shrinking toward one shared rate instead cannot change the ranking at all (it is a monotone transform), which a check on 40 tours confirmed as exactly 0.0 difference.</p></div>
<h2>Are the probabilities good, not just the picks? Brier and log loss</h2><div class="card"><p style="margin-top:0">Overlap only checks the top-k ranking. This scores every model's per-song play probability on every held-out show (lower loss is better). Reference column is the recency model's own loss; the other columns are the loss difference vs recency times 1000, so <b>positive means worse than recency</b>. Mean over 40 synthetic tours, paired on identical folds.</p><table><tr><th>Regime, metric</th><th>Recency loss</th>{''.join('<th>' + escape(n) + '</th>' for n in _pq_names)}</tr>{pq_rows}</table>
<p class="note">With drift, no alternative beats recency at decay 0.85 on either loss (pooled carry-over ties). Without drift, carry-over and shrinkage have lower Brier, and a slower decay lowers log loss, so the probabilities improve in places where the top-k picks did not. Synthetic data only.</p></div>
<h2>Do the models rank all candidate songs well? Average precision and AUC</h2><div class="card"><p style="margin-top:0">Overlap fixes the set size to the true length. This ranks every song seen so far by each model's probability and scores the ranking against what was played (higher is better). Reference column is the recency model's own score; the other columns are the score difference vs recency in percentage points, so <b>negative means worse than recency</b>. Mean over 40 synthetic tours, paired on identical folds.</p><table><tr><th>Regime, metric</th><th>Recency score</th>{''.join('<th>' + escape(n) + '</th>' for n in _pq_names)}</tr>{rk_rows}</table>
<p class="note">Rankings agree with the other scoreboards: with drift nothing beats recency at 0.85 (decay 0.7 is +0.14 points on average precision, a tiny gain that wins on only 62% of tours), and slower decays and frequency lose clearly. Without drift only carry-over is better (+0.5 AP, +0.4 AUC). Synthetic tours only.</p></div>
<h2>Can we promise a recall? Conformal shortlists</h2><div class="card"><p style="margin-top:0">Instead of a fixed set size, pick a target recall and let the model's own past folds set the probability cut-off (split-conformal quantile, using earlier shows only). Recall counts songs already seen on the tour. Mean over 40 synthetic tours; the last column is a fixed top-k list of the same average length.</p><table><tr><th>Tours</th><th>Target recall</th><th>Achieved recall</th><th>Shortlist size</th><th>Top-k recall, same size</th></tr>{sh_rows}</table></div>
<p class="note">The achieved recall lands within about a point of the target, so the promise holds. It is not a better ranking: a fixed top-k of the same length recalls the same amount (within 1 point), so the conformal rule just tells you how long the list must be. Synthetic data only.</p>

<h2>How much history is enough? Cold start</h2><div class="card"><p style="margin-top:0">Song overlap by the number of earlier shows available, averaged over 40 synthetic tours (every fold from the third show on).</p><table><tr><th>Tours</th><th>Model</th><th>2-4 shows</th><th>5-9</th><th>10-19</th><th>20-35</th></tr>{lc_rows}</table>
<p class="note">With drift, plain frequency gets worse as history piles up (old shows dilute the recent rotation) while recency holds its level, so the recency advantage grows from under a point to about 7 points. Without drift all models are within a few points everywhere. History size is also tour position here (late shows have an encore and more songs), so compare models within a column, not columns with each other.</p></div>
<h2>Where do the misses come from?</h2><div class="card"><p style="margin-top:0">The recency model recovers {ea['overlap']:.0%} of played songs (pooled over {ea['shows_scored']} shows). Only songs never played earlier are out of reach, and that caps recovery at {ea['ceiling']:.0%}; just {ea['unreachable_share']:.0%} of misses are of that kind. The rest are rotation errors: songs it knew about but left out.</p>
<div class="grid"><div><table><tr><th>Most often missed</th><th>Shows</th></tr>{miss_rows}</table></div><div><table><tr><th>Most often wrongly picked</th><th>Shows</th></tr>{spur_rows}</table></div></div></div>
<h2>Do the surprise picks land?</h2><div class="card"><table><tr><th>Ranking rule</th><th>Top-5 actually played</th><th>Random rotating song</th></tr>{sur_rows}</table>
<p class="note">Each rule picks 5 rotating songs per show from earlier shows only. The old "due" rule did not beat a random pick; ranking by recent play probability did, by a few points on 31 synthetic shows. The list above uses that rule.</p>
<table><tr><th>Across 40 synthetic tours</th><th>Lift over random, points (95% interval)</th><th>Tours won</th></tr>{sl_rows}</table>
<p class="note">Same comparison repeated on 40 independent tours (top-5 precision minus the random-pick base rate): the recency rule's edge holds up, the "due" rule is reliably worse than random.</p></div>
<h2>Are the probabilities honest?</h2><div class="card"><table><tr><th>Predicted bin</th><th>Avg predicted</th><th>Actually played</th><th>Cases</th></tr>{rel_rows}</table>
<p class="note">Brier score: {br:.3f} (lower is better). Well-calibrated means the two percentage columns match. Isotonic recalibration (fit only on earlier shows) moves Brier from {br_raw:.4f} to {br_cal:.4f} on the same cases after a 3-fold warm-up: a small gain on this synthetic tour.</p></div>
<h2>Every song</h2><div class="card"><table><tr><th>Song</th><th>Play rate</th><th></th><th>Set position</th></tr>{rows}</table>
<p class="note">Set position: 0 = opener, 1 = closer.</p></div></main></body></html>"""
(ROOT / "docs/index.html").write_text(html)
print("wrote docs/index.html")
