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
