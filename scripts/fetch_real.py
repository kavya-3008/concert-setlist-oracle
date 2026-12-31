"""Clean a raw setlist.fm response (saved from /artist/<mbid>/setlists pages) into data/real/<name>.json.

Network use is kept out of the library and tests: this script only reads a raw dump file.
Usage: python3 scripts/fetch_real.py raw.json the_1975 "Still… At Their Very Best" 2026-12-30 [min_songs]
The raw dump is a JSON list of setlist.fm `setlist` objects. Fetching it needs SETLISTFM_API_KEY
(never stored); see README for the polite-rate rules used (<=150 requests, >=0.6 s apart).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MIN_SONGS = 20  # drops festival slots and partial/incomplete lists


def clean(raw: list[dict], tour: str, min_songs: int = MIN_SONGS) -> list[dict]:
    shows, seen = [], set()
    for s in raw:
        if s.get("tour", {}).get("name") != tour:
            continue
        songs = [x["name"].strip() for st in s["sets"]["set"] for x in st["song"]
                 if x.get("name", "").strip() and not x.get("tape")]
        if len(songs) < min_songs:
            continue
        d, m, y = s["eventDate"].split("-")
        key = (f"{y}-{m}-{d}", s["venue"]["city"]["name"])
        if key in seen:
            continue
        seen.add(key)
        shows.append({"date": key[0], "city": key[1], "songs": songs})
    return sorted(shows, key=lambda r: r["date"])


if __name__ == "__main__":
    raw_path, slug, tour, fetched = sys.argv[1:5]
    min_songs = int(sys.argv[5]) if len(sys.argv) > 5 else MIN_SONGS
    shows = clean(json.loads(Path(raw_path).read_text()), tour, min_songs)
    out = {"artist": slug, "tour": tour, "source": "Setlist data from setlist.fm (https://www.setlist.fm)",
           "date_fetched": fetched, "filter": f"only shows with at least {min_songs} songs", "shows": shows}
    Path(f"data/real/{slug}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(len(shows), "shows")
