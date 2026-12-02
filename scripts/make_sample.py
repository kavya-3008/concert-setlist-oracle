"""Generate a synthetic tour by a fictional band, with realistic drift. Run: PYTHONPATH=. python3 scripts/make_sample.py"""
import json
from pathlib import Path

from oracle.synth import generate_tour

shows = [{"date": s.date, "city": s.city, "songs": list(s.songs)} for s in generate_tour(seed=11)]
Path(__file__).resolve().parent.parent.joinpath("data/sample_tour.json").write_text(json.dumps(shows, indent=1))
print(f"wrote {len(shows)} shows")
