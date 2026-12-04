#!/usr/bin/env python3
"""Re-derive every figure on the site from the scores and the audio, and check the pages. Exit 1 on any failure.

    PYTHONPATH=tools python3 tools/check_site.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
fails = []


def check(ok, msg):
    if not ok:
        fails.append(msg)
        print("FAIL", msg)


tracks = json.loads((SITE / "tracks.json").read_text(encoding="utf-8"))
figs = {f["label"]: f["value"] for f in json.loads((SITE / "figures.json").read_text(encoding="utf-8"))}
scores = {p.stem: p for p in (ROOT / "scores").glob("*/*.json")}
check(set(scores) == {t["id"] for t in tracks}, "tracks.json and scores/ list different tracks")

total, worst_seam, peak, size = 0.0, 0.0, -99.0, 0
for t in tracks:
    sid = t["id"]
    ogg = SITE / "audio" / f"{sid}.ogg"
    check(ogg.exists() and (SITE / "spec" / f"{sid}.png").exists() and (SITE / f"t-{sid}.html").exists(), f"{sid}: audio, strip or page missing")
    check((SITE / "scores" / f"{sid}.json").read_bytes() == scores[sid].read_bytes(), f"{sid}: site/scores copy differs from scores/")
    png = (SITE / "spec" / f"{sid}.png").read_bytes()[:8]
    check(png == bytes.fromhex("89504e470d0a1a0a"), f"{sid}: strip is not a PNG")
    check(ogg.read_bytes()[:4] == b"OggS", f"{sid}: not an Ogg file")
    x, sr = sf.read(ogg, dtype="float32")
    dur = len(x) / sr
    pk = 20 * np.log10(np.abs(x).max() + 1e-12)
    check(abs(dur - t["duration_s"]) < 0.15, f"{sid}: duration {dur:.2f} vs {t['duration_s']}")
    check(pk < -1.0, f"{sid}: decoded peak {pk:.2f} dBFS is not below -1")
    check(t["seam_ratio"] < 1.5, f"{sid}: loop seam {t['seam_ratio']} is not under 1.5")
    total += t["duration_s"]
    worst_seam = max(worst_seam, t["seam_ratio"])
    peak = max(peak, t["ogg_peak_dbfs"])
    size += ogg.stat().st_size

m, s = divmod(int(round(total)), 60)
check(figs["Tracks"] == len(scores), "figure Tracks")
check(figs["Total length"] == f"{m}:{s:02d}", f"figure Total length {figs['Total length']} vs {m}:{s:02d}")
check(figs["Worst loop seam"] == worst_seam, "figure Worst loop seam")
check(figs["Highest peak"] == peak, "figure Highest peak")
check(figs["OGG size"] == f"{size // 1024} KB", "figure OGG size")

# wired tracks agree with the mods when they sit beside this repo
for game, repo in (("khemet", "terraria-khemet"), ("asgard", "terraria-asgard")):
    npcs = ROOT.parent / repo / "content" / "npcs.json"
    if not npcs.exists():
        print("note:", repo, "not beside this repo; wiring not re-checked")
        continue
    live = {n["music_track"] for n in json.loads(npcs.read_text(encoding="utf-8")) if n.get("music_track")}
    mine = {t["id"] for t in tracks if t["game"] == game and t["plays"]}
    check(live == mine, f"{game}: wired tracks {sorted(mine)} differ from the mod's music_track values {sorted(live)}")
    for sid in live:
        check((ROOT.parent / repo / "content" / "music" / f"{sid}.json").read_bytes() == scores[sid].read_bytes(), f"{sid}: score differs from the copy in {repo}")

# pages
pages = sorted(SITE.glob("*.html"))
check(len(pages) == 5 + len(tracks), f"expected {5 + len(tracks)} pages, found {len(pages)}")
for p in pages:
    h = p.read_text(encoding="utf-8")
    check('<link rel="icon" href="favicon.svg" type="image/svg+xml">' in h, f"{p.name}: favicon link")
    check(re.search(r'<link rel="canonical" href="https://terraria-music\.shadw\.app/', h) is not None, f"{p.name}: canonical")
    check("<h1" in h and h.count("<h1") == 1, f"{p.name}: needs exactly one h1")
    for ref in re.findall(r'(?:href|src)="([^"#]+)', h):
        if ref.startswith(("http://", "https://", "mailto:")):
            check(ref.startswith("https://terraria-music.shadw.app/"), f"{p.name}: external reference {ref}")
            continue
        check((SITE / ref).exists(), f"{p.name}: broken link {ref}")
check("\r" not in (SITE / "style.css").read_text(encoding="utf-8"), "style.css has CRLF")
for f in ("vercel.json", "site/vercel.json"):
    v = json.loads((ROOT / f).read_text(encoding="utf-8"))
    check(v.get("framework") is None and v.get("cleanUrls") is True and v.get("fluid") is True, f"{f}: framework null, cleanUrls, fluid")
check(json.loads((ROOT / "vercel.json").read_text())["outputDirectory"] == "site" and json.loads((SITE / "vercel.json").read_text())["outputDirectory"] == ".", "outputDirectory")
print("site check:", "FAILED" if fails else "ok", f"({len(tracks)} tracks, {len(pages)} pages)")
sys.exit(1 if fails else 0)
