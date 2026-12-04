#!/usr/bin/env python3
"""Render every score in scores/ with the vendored gdmusic, then write the static site into site/.

    PYTHONPATH=tools python3 tools/build.py            # needs numpy, Pillow, soundfile
    PYTHONPATH=tools python3 tools/build.py --force    # ignore the render cache

Inputs : scores/<game>/<id>.json   (gdmusic scores, copied from the mod repositories by tools/sync_scores.py)
Outputs: site/audio/<id>.ogg, site/spec/<id>.png, site/scores/<id>.json, site/tracks.json, site/*.html, sitemap, robots, og.png
Everything shown on the site is computed here from the scores and the rendered audio; tools/check_site.py re-derives it.
"""
from __future__ import annotations

import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
SR = 32000
DOMAIN = "https://terraria-music.shadw.app"
GAMES = {
    "khemet": dict(name="Khemet", repo="terraria-khemet", line="Egypt in Terraria", ramp=((236, 227, 207), (42, 157, 143), (11, 42, 58)), ink="#0b2a3a", accent="#1b6b86"),
    "asgard": dict(name="Asgard", repo="terraria-asgard", line="The Norse world in Terraria", ramp=((236, 227, 207), (179, 38, 30), (43, 10, 8)), ink="#2b0a08", accent="#b3261e"),
}
ORDER = ["khemet_sands", "khemet_tomb", "khemet_judgement", "khemet_sunrise", "khemet_apep",
         "asgard_valhalla", "asgard_fenrir", "asgard_nidhogg", "asgard_surtr", "asgard_hel", "asgard_ragnarok"]
OVERRIDE = {  # tracks whose score predates the game/role meta
    "khemet_judgement": dict(title="Judgement of the Duat", role="Boss: Anubis, the Judge"),
    "asgard_ragnarok": dict(title="Ragnarok", role="Boss: the first Asgard theme, kept in the library"),
}
WIRED = {  # which boss plays it in the mod today (from each mod's content/npcs.json, checked by check_site.py)
    "khemet_tomb": "The Forgotten Pharaoh", "khemet_judgement": "Anubis, the Judge", "khemet_sunrise": "The Sun Pharaoh", "khemet_apep": "Apep, the Devourer",
    "asgard_fenrir": "Fenrir, the Bound Wolf", "asgard_nidhogg": "Nidhögg", "asgard_surtr": "Surtr, Lord of Muspelheim", "asgard_hel": "Hel, Queen of Niflheim",
}
E = html.escape


def sha(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:16]


def engine_hash() -> str:
    h = hashlib.sha256()
    for f in sorted((ROOT / "tools" / "gdmusic").glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- rendering
def spectrogram_strip(audio: np.ndarray, game: str, path: Path, cols=600, bins=44):
    """A print-like strip: log-frequency bins by time columns, paper to game colour to ink. Returns nothing; writes a PNG."""
    x = audio.mean(axis=0) if audio.ndim == 2 else audio
    n = 2048
    hop = max(1, (len(x) - n) // cols)
    win = np.hanning(n)
    frames = np.stack([x[i * hop:i * hop + n] * win for i in range(cols) if i * hop + n <= len(x)])
    mag = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    edges = np.geomspace(70, 9000, bins + 1)
    rows = np.zeros((bins, mag.shape[0]))
    for b in range(bins):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if sel.any():
            rows[b] = mag[:, sel].mean(axis=1)
    db = 20 * np.log10(rows + 1e-9)
    hi = np.percentile(db, 99.5)
    v = np.clip((db - (hi - 42)) / 42, 0, 1) ** 0.8
    v = v[::-1]  # low frequencies at the bottom
    r0, r1, r2 = (np.array(c, float) for c in GAMES[game]["ramp"])
    t = v[..., None]
    rgb = np.where(t < .55, r0 + (r1 - r0) * (t / .55), r1 + (r2 - r1) * ((t - .55) / .45))
    img = Image.fromarray(rgb.astype("uint8"), "RGB").resize((cols * 2, bins * 2), Image.NEAREST)
    img.save(path, optimize=True)


def render_all(force: bool):
    from gdmusic import analysis, summary
    from gdmusic.engine import render_score
    cache_p = SITE / "tracks.json"
    old = {t["id"]: t for t in json.loads(cache_p.read_text(encoding="utf-8"))} if cache_p.exists() and not force else {}
    eh = engine_hash()
    tracks = []
    files = {p.stem: (g.name, p) for g in sorted((ROOT / "scores").iterdir()) if g.is_dir() for p in g.glob("*.json")}
    for sid in ORDER:
        if sid not in files:
            raise SystemExit(f"score missing: {sid}")
    extra = sorted(set(files) - set(ORDER))
    if extra:
        raise SystemExit(f"scores not in ORDER (add them to tools/build.py): {extra}")
    for sid in ORDER:
        game, p = files[sid]
        raw = p.read_bytes()
        key = sha(raw, eh, SR)
        ogg, png = SITE / "audio" / f"{sid}.ogg", SITE / "spec" / f"{sid}.png"
        score = json.loads(raw)
        if sid in old and old[sid].get("key") == key and ogg.exists() and png.exists():
            t = old[sid]
        else:
            print("render", sid, flush=True)
            audio, info = render_score(score, SR)
            rep = analysis.measure(audio, SR)
            x = np.clip(audio.T, -1, 1).astype("float32")
            with sf.SoundFile(str(ogg), "w", SR, 2, format="OGG", subtype="VORBIS") as f:  # chunked: one big write overflows libvorbis' stack on Windows
                for i in range(0, len(x), 8192):
                    f.write(x[i:i + 8192])
            dec, dsr = sf.read(ogg, dtype="float32")
            m = analysis.measure(dec.T, dsr)
            spectrogram_strip(audio, game, png)
            md = summary.summarize(score, info)
            t = dict(
                id=sid, key=key, game=game, duration_s=round(rep["duration_s"], 1), peak_dbfs=rep["peak_dbfs"], lufs=rep["lufs"],
                seam_ratio=rep["seam_ratio"], quiet_seconds=rep["quiet_seconds"], ogg_bytes=ogg.stat().st_size,
                ogg_peak_dbfs=m["peak_dbfs"], ogg_seam_ratio=m["seam_ratio"], sections=info["sections"], bars=info["bars"], summary=md,
            )
        meta = score["meta"]
        ov = OVERRIDE.get(sid, {})
        t.update(
            title=ov.get("title") or meta["title"], role=ov.get("role") or meta.get("role", "Music"), blurb=meta.get("description", ""),
            tempo=score["tempo"], meter=score["meter"], tonic=score["key"], mode=score["mode"],
            instruments=sorted({v["inst"] for v in score["layers"].values() if v.get("inst")} | ({"percussion"} if any(v["role"] == "perc" for v in score["layers"].values()) else set())),
            plays=WIRED.get(sid), n_layers=len(score["layers"]),
        )
        shutil.copyfile(p, SITE / "scores" / f"{sid}.json")
        tracks.append(t)
    return tracks


# ---------------------------------------------------------------- pages
def mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def nav(cur):
    items = [("index", "Wall"), ("khemet", "Khemet"), ("asgard", "Asgard"), ("scores", "Scores"), ("about", "About")]
    a = "".join(f'<a href="{s}.html"{" aria-current=page" if s == cur else ""}>{n}</a>' for s, n in items)
    return f'<nav aria-label="Main">{a}</nav>'


def page(slug, title, desc, body, cur, og="og.png", jsonld=""):
    url = f"{DOMAIN}/" if slug == "index" else f"{DOMAIN}/{slug}"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{E(title)}</title>
<meta name="description" content="{E(desc)}">
<link rel="canonical" href="{url}">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<meta name="theme-color" content="#ece3cf">
<meta property="og:type" content="website">
<meta property="og:title" content="{E(title)}">
<meta property="og:description" content="{E(desc)}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{DOMAIN}/{og}">
<meta name="twitter:card" content="summary_large_image">
<link rel="stylesheet" href="style.css">
{jsonld}</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <a class="brand" href="index.html" aria-label="Terraria Music, home"><img src="favicon.svg" width="28" height="28" alt=""><span>TERRARIA<b>MUSIC</b></span></a>
  {nav(cur)}
</header>
<main id="main">
{body}
</main>
<footer class="foot">
  <p>Scores by SolutionsAsService, rendered by <code>gdmusic</code> (deterministic: the same score is always the same audio). Not affiliated with Re-Logic. Terraria is a trademark of its owner.</p>
  <p class="small">Every figure on this site is computed from the scores and the rendered audio. How a track <em>sounds</em> in the game is unverified until a person has played it there.</p>
</footer>
<script src="player.js" defer></script>
</body>
</html>
"""


def tape(t, big=False):
    g = GAMES[t["game"]]
    return f"""<li class="tape tape-{t['game']}" data-id="{t['id']}" data-dur="{t['duration_s']}">
  <button class="pl" type="button" data-play="audio/{t['id']}.ogg" data-title="{E(t['title'])}" aria-label="Play {E(t['title'])}"><span class="ico" aria-hidden="true"></span></button>
  <div class="lab"><a class="ti" href="t-{t['id']}.html">{E(t['title'])}</a><span class="me">{E(t['tonic'])} {E(t['mode'].replace('_', ' '))} · {t['tempo']} bpm · {mmss(t['duration_s'])}</span></div>
  <div class="strip" role="slider" tabindex="0" aria-label="Position in {E(t['title'])}" aria-valuemin="0" aria-valuemax="{int(t['duration_s'])}" aria-valuenow="0" style="background-image:url(spec/{t['id']}.png)"><i class="head"></i></div>
</li>"""


def tape_list(ts):
    return '<ul class="tapes">' + "".join(tape(t) for t in ts) + "</ul>"


def build_pages(tracks, figs):
    by_game = {g: [t for t in tracks if t["game"] == g] for g in GAMES}
    total = sum(t["duration_s"] for t in tracks)
    pages = []

    # ---- home: the wall
    kh, asg = by_game["khemet"], by_game["asgard"]
    body = f"""
<section class="hero" aria-labelledby="h1">
  <h1 id="h1"><span class="w1">TERRARIA</span><span class="w2">MUSIC</span></h1>
  <p class="lede"><strong>{len(tracks)} tracks</strong>, {mmss(total)} of loops, written as data and rendered by code. Press a tape to play it; click the strip to jump.</p>
</section>
<section class="wall" aria-label="All tracks">
  <div class="col col-khemet"><h2><a href="khemet.html">Khemet <small>{len(kh)} tracks · Egypt</small></a></h2>{tape_list(kh)}</div>
  <div class="col col-asgard"><h2><a href="asgard.html">Asgard <small>{len(asg)} tracks · Norse</small></a></h2>{tape_list(asg)}</div>
</section>
<section class="cols3">
  <article><h2>Boss themes, one each</h2><p>Eight of these play in the mods today, one per boss: {len([t for t in tracks if t['plays']])} bosses, {len([t for t in tracks if not t['plays']])} more kept for later.</p></article>
  <article><h2>Scores are JSON</h2><p>Key, mode, tempo, a melody in scale degrees and a list of layers. Read one, change a number, render again. <a href="scores.html">The format →</a></p></article>
  <article><h2>Loops that close</h2><p>The tail wraps onto the head, so the last sample flows into the first. The seam is measured, not hoped for. <a href="about.html">What is measured →</a></p></article>
</section>"""
    pages.append(("index", "Terraria Music · scores and loops for the Khemet and Asgard mods", f"{len(tracks)} Terraria mod tracks written as JSON scores and rendered by code: Egyptian and Norse boss themes you can play, read and reuse.", body, "index"))

    # ---- game pages
    for g, ts in by_game.items():
        gi = GAMES[g]
        rows = ""
        for t in ts:
            rows += f"""<article class="card">{tape(t).replace('<li', '<div', 1).replace('</li>', '</div>')}
<p>{E(t['blurb'])}</p><p class="small">{E(t['role'])}{' · plays for <strong>' + E(t['plays']) + '</strong>' if t['plays'] else ' · not wired to a boss yet'} · <a href="t-{t['id']}.html">notes and score →</a></p></article>"""
        body = f"""<section class="gamehead gamehead-{g}"><p class="kicker">{E(gi['line'])}</p><h1>{gi['name']}</h1>
<p class="lede">{len(ts)} tracks, {mmss(sum(t['duration_s'] for t in ts))} in all. The mod repository is <code>{gi['repo']}</code>; each boss theme is a score in its <code>content/music</code> folder.</p></section>
<section class="cards">{rows}</section>"""
        pages.append((g, f"{gi['name']} · Terraria Music", f"The {len(ts)} {gi['name']} tracks for Terraria: scores, loops and which boss plays each.", body, g))

    # ---- track pages
    for t in tracks:
        gi = GAMES[t["game"]]
        secs = "".join(
            f'<li style="flex:{s["end_s"] - s["start_s"]:.2f}" title="{E(s["name"])}: bars {s["start_bar"]}–{s["start_bar"] + s["bars"] - 1}, {mmss(s["start_s"])}–{mmss(s["end_s"])}"><span>{E(s["name"])}</span><em>{mmss(s["start_s"])}</em></li>'
            for s in t["sections"])
        form = "; ".join(f'{E(s["name"])} (bars {s["start_bar"]}–{s["start_bar"] + s["bars"] - 1}, {mmss(s["start_s"])})' for s in t["sections"])
        use = (f'<p>In the mod this plays for <strong>{E(t["plays"])}</strong>. Set <code>"music_track": "{t["id"]}"</code> on a boss in <code>content/npcs.json</code> and keep the score in <code>content/music/</code>; the generator renders it into the mod.</p>'
               if t["plays"] else f'<p>Not wired to a boss. To use it, copy the score to a mod\'s <code>content/music/</code> and set <code>"music_track": "{t["id"]}"</code> on an NPC.</p>')
        meter = f'{t["meter"]}/4' if t["meter"] != 6 else "6/8"
        body = f"""<section class="trackhead trackhead-{t['game']}"><p class="kicker"><a href="{t['game']}.html">{gi['name']}</a> · {E(t['role'])}</p><h1>{E(t['title'])}</h1>
<p class="lede">{E(t['blurb'])}</p></section>
<section class="stage"><ul class="tapes">{tape(t, True)}</ul><ol class="form" aria-label="Form of the piece">{secs}</ol></section>
<section class="facts">
 <dl><div><dt>Key</dt><dd>{E(t['tonic'])} {E(t['mode'].replace('_', ' '))}</dd></div><div><dt>Tempo</dt><dd>{t['tempo']} bpm</dd></div><div><dt>Meter</dt><dd>{meter}</dd></div>
 <div><dt>Loop</dt><dd>{mmss(t['duration_s'])} · {t['bars']} bars</dd></div><div><dt>Loudness</dt><dd>{t['lufs']} LUFS</dd></div><div><dt>Loop seam</dt><dd>{t['seam_ratio']} <small>(under 1.5 is clean)</small></dd></div></dl>
 <p><strong>Instruments:</strong> {E(', '.join(t['instruments']))}.</p><p><strong>Form:</strong> {form}.</p>
 <p class="dl"><a href="audio/{t['id']}.ogg" download>Download OGG ({t['ogg_bytes'] // 1024} KB)</a> · <a href="scores/{t['id']}.json" download>Download score (JSON)</a></p>
</section>
<section class="use"><h2>Use it</h2>{use}</section>"""
        pages.append((f"t-{t['id']}", f"{t['title']} · {gi['name']} · Terraria Music", f"{t['title']}: {t['blurb']}", body, t["game"]))

    # ---- scores
    ex = json.dumps(json.loads((ROOT / "scores" / "asgard" / "asgard_hel.json").read_text(encoding="utf-8")), indent=1)
    body = f"""<section class="gamehead"><p class="kicker">The format</p><h1>Scores</h1><p class="lede">A score is one JSON file. The same score always renders the same audio, so the file is the music.</p></section>
<section class="prose">
<h2>What is in one</h2>
<ul><li><code>tempo</code>, <code>meter</code>, <code>key</code>, <code>mode</code> (major, minor, dorian, phrygian, lydian, mixolydian, harmonic_minor ...), a <code>seed</code> for the small human wobbles.</li>
<li><code>layers</code>: each is a role (<code>lead</code>, <code>pad</code>, <code>bass</code>, <code>arp</code>, <code>perc</code>, <code>sparkle</code>) and an instrument (<code>bowed</code>, <code>ocarina</code>, <code>kalimba</code>, <code>glass</code> ...).</li>
<li><code>phrases</code>: a melody in scale degrees, <code>5,:1 1:1.5</code> meaning degree 5 an octave down for one beat, then degree 1 for a beat and a half.</li>
<li><code>progs</code> and <code>sections</code>: chords per bar and which layers play how loudly in each part. The last section is a quiet chord that leads back into the first, so the loop closes.</li></ul>
<h2>Render one</h2>
<pre><code>pip install numpy pillow soundfile
PYTHONPATH=tools python3 tools/build.py</code></pre>
<h2>A whole score: {E(next(t['title'] for t in tracks if t['id'] == 'asgard_hel'))}</h2>
<pre><code>{E(ex)}</code></pre>
<p class="small">The renderer is <code>gdmusic</code>, vendored in <code>tools/gdmusic</code> from the gdada repository.</p>
</section>"""
    pages.append(("scores", "Scores · Terraria Music", "How a Terraria Music score is written: key, mode, layers, phrases, sections.", body, "scores"))

    # ---- about
    meas = "".join(f'<tr><th scope="row">{E(a)}</th><td>{E(str(b))}</td><td>{E(c)}</td></tr>' for a, b, c in figs)
    body = f"""<section class="gamehead"><p class="kicker">About</p><h1>What this is, and how sure</h1>
<p class="lede">A library of the music for two Terraria mods, <code>terraria-khemet</code> and <code>terraria-asgard</code>, with a player and the scores behind every track.</p></section>
<section class="prose">
<h2>Measured</h2>
<p>These come from the rendered audio, computed by <code>tools/build.py</code> and re-derived by <code>tools/check_site.py</code>.</p>
<table><thead><tr><th>Figure</th><th>Value</th><th>How</th></tr></thead><tbody>{meas}</tbody></table>
<h2>Not verified</h2>
<ul><li><strong>How it sounds.</strong> Nobody has listened to these as music critics; the loudness and seam numbers show they are clean loops, not that they are good.</li>
<li><strong>In the game.</strong> The real tModLoader server loads the mods with the tracks inside. A game client was not run, so what plays in a boss fight is unverified.</li>
<li><strong>Taste.</strong> The tracks come from small rule-based instruments (felt piano, bowed strings, ocarina). They are not recordings.</li></ul>
<h2>Credit</h2><p>Scores and code by SolutionsAsService. Built with <code>gdmusic</code>.</p>
</section>"""
    pages.append(("about", "About · Terraria Music", "What Terraria Music measures, what it does not, and who made it.", body, "about"))
    return pages


def compute_figures(tracks):
    total = sum(t["duration_s"] for t in tracks)
    return [
        ("Tracks", len(tracks), "count of scores in scores/*/"),
        ("Total length", mmss(total), "sum of the decoded loop lengths"),
        ("Wired to a boss", len([t for t in tracks if t["plays"]]), "tracks whose id is a music_track in a mod's npcs.json"),
        ("Worst loop seam", max(t["seam_ratio"] for t in tracks), "largest step across the wrap divided by the largest step beside it; under 1.5 is clean"),
        ("Highest peak", max(t["ogg_peak_dbfs"] for t in tracks), "dBFS of the decoded OGG; below 0 means no clipping"),
        ("OGG size", f"{sum(t['ogg_bytes'] for t in tracks) // 1024} KB", "sum of site/audio/*.ogg"),
    ]


# ---------------------------------------------------------------- og image
def make_og(tracks):
    W, H = 1200, 630
    im = Image.new("RGB", (W, H), (236, 227, 207))
    d = ImageDraw.Draw(im)
    y = 40
    for g in ("khemet", "asgard"):
        for t in [x for x in tracks if x["game"] == g]:
            sp = Image.open(SITE / "spec" / f"{t['id']}.png").resize((560, 38), Image.NEAREST)
            x0 = 40 if g == "khemet" else 600
            yy = 190 + [x for x in tracks if x["game"] == g].index(t) * 70
            im.paste(sp, (x0, yy))
    try:
        f1 = ImageFont.truetype("C:/Windows/Fonts/impact.ttf", 120)
        f2 = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 30)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((40, 30), "TERRARIA MUSIC", font=f1, fill=(20, 17, 13))
    d.text((44, 150), "KHEMET", font=f2, fill=(27, 107, 134))
    d.text((604, 150), "ASGARD", font=f2, fill=(179, 38, 30))
    im.save(SITE / "og.png", optimize=True)


def main():
    force = "--force" in sys.argv
    for d in ("audio", "spec", "scores"):
        (SITE / d).mkdir(parents=True, exist_ok=True)
    tracks = render_all(force)
    figs = compute_figures(tracks)
    (SITE / "tracks.json").write_text(json.dumps(tracks, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (SITE / "figures.json").write_text(json.dumps([{"label": a, "value": b, "how": c} for a, b, c in figs], indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    make_og(tracks)
    pages = build_pages(tracks, figs)
    for slug, title, desc, body, cur in pages:
        (SITE / f"{slug}.html").write_text(page(slug, title, desc, body, cur), encoding="utf-8", newline="\n")
    urls = [f"{DOMAIN}/" if s == "index" else f"{DOMAIN}/{s}" for s, *_ in pages]
    (SITE / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "".join(f"<url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n", encoding="utf-8", newline="\n")
    (SITE / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {DOMAIN}/sitemap.xml\n", encoding="utf-8", newline="\n")
    print(f"built {len(pages)} pages, {len(tracks)} tracks")


if __name__ == "__main__":
    main()
