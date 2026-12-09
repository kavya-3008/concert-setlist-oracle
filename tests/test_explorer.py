import json
import shutil
import subprocess
from pathlib import Path

import pytest

from oracle.recency import RecencyModel
from oracle.synth import generate_tour

JS = Path(__file__).resolve().parent.parent / "oracle" / "explorer.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_js(shows, upto, decay):
    payload = json.dumps([{"songs": list(s.songs)} for s in shows])
    code = (f"const {{recencyPredict}}=require({json.dumps(str(JS))});"
            f"console.log(JSON.stringify(recencyPredict({payload},{upto},{decay})));")
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)


@pytest.mark.parametrize("seed,upto,decay", [(11, 10, 0.85), (11, 35, 0.5), (3, 6, 1.0), (7, 20, 0.7), (21, 2, 0.9)])
def test_js_matches_python_recency_model(seed, upto, decay):
    shows = generate_tour(seed=seed)
    py = RecencyModel(decay).fit(shows[:upto])
    out = run_js(shows, upto, decay)
    assert out["setlist"] == py.predict()
    for song, p in py.prob.items():
        assert out["prob"][song] == pytest.approx(p, abs=1e-12)


def test_js_rounds_half_to_even_like_python():
    # average length 2.5 -> Python round() gives 2
    from oracle.data import Show
    shows = [Show("2026-01-01", "A", ("x", "y")), Show("2026-01-02", "A", ("x", "y", "z"))]
    assert len(run_js(shows, 2, 0.85)["setlist"]) == len(RecencyModel(0.85).fit(shows).predict()) == 2


def run_node(expr):
    code = f"const m=require({json.dumps(str(JS))});console.log(JSON.stringify({expr}));"
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)


def test_js_forced_length_matches_python():
    shows = generate_tour(seed=5)
    payload = json.dumps([{"songs": list(s.songs)} for s in shows])
    out = run_node(f"m.recencyPredict({payload},12,0.8,7)")
    assert out["setlist"] == RecencyModel(0.8).fit(shows[:12]).predict(length=7)


def test_js_backtest_matches_python_compare():
    from oracle.evaluate import compare
    shows = generate_tour(seed=11)
    payload = json.dumps([{"songs": list(s.songs)} for s in shows])
    out = run_node(f"m.backtestRecency({payload},0.85)")
    py = compare(shows, {"r": lambda: RecencyModel(0.85)})["r"]["overlap"]
    assert out["overlap"] == pytest.approx(py, abs=1e-12)
    assert out["scored"] == len(shows) - 5


def test_parse_tour_sorts_by_date_and_trims():
    rows = [{"date": f"2026-01-0{d}", "city": "X", "songs": [" a ", "b"]} for d in (3, 1, 2, 5, 4)]
    rows[0]["songs"] = ["z", "b"]
    out = run_node(f"m.parseTour({json.dumps(json.dumps(rows))})")
    assert [s["date"] for s in out] == [f"2026-01-0{d}" for d in range(1, 6)]
    assert out[0]["songs"] == ["a", "b"] and out[2]["songs"] == ["z", "b"]


def test_parse_tour_accepts_wrapped_and_dateless():
    rows = [{"songs": ["a", "b"]} for _ in range(5)]
    out = run_node(f"m.parseTour({json.dumps(json.dumps({'shows': rows}))})")
    assert len(out) == 5 and out[0]["date"] == ""


@pytest.mark.parametrize("text,msg", [
    ("not json", "Not valid JSON"),
    ('{"a": 1}', "Expected a list"),
    ('[{"songs": "x"}]', "no \"songs\" list"),
    ('[{"songs": []}]', "empty setlist"),
    ('[{"songs": [1]}]', "non-empty string"),
    ('[{"songs": ["a"]}]', "at least 5"),
])
def test_parse_tour_rejects_bad_input(text, msg):
    code = f"const m=require({json.dumps(str(JS))});try{{m.parseTour({json.dumps(text)})}}catch(e){{console.log(e.message)}}"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    assert msg in out
