#!/usr/bin/env python3
"""Copy the boss-theme scores from the sibling mod repositories into scores/<game>/ (the library's own tracks, e.g. ambient ones, stay).
    python3 tools/sync_scores.py
Then: PYTHONPATH=tools python3 tools/build.py && PYTHONPATH=tools python3 tools/check_site.py"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for game, repo in (("khemet", "terraria-khemet"), ("asgard", "terraria-asgard")):
    src = ROOT.parent / repo / "content" / "music"
    if not src.exists():
        print("skip", repo, "(not beside this repo)")
        continue
    for p in sorted(src.glob("*.json")):
        shutil.copyfile(p, ROOT / "scores" / game / p.name)
        print("synced", game, p.name)
