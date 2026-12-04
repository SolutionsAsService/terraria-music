# Terraria Music

All the music for the SHADW Terraria mods in one place: **11 tracks**, each a JSON score rendered to a seamless loop by `gdmusic`, with a front-end to play them, read how they are built and take the scores.

Live address (when deployed): `https://terraria-music.shadw.app/`

| | |
|---|---|
| `scores/khemet/`, `scores/asgard/` | the scores (source of truth for the library; boss themes are copies of each mod's `content/music/`) |
| `tools/gdmusic/` | the renderer, vendored from the gdada repository (numpy only) |
| `tools/build.py` | renders every score to `site/audio/*.ogg`, draws a spectrogram strip, writes every page and the figures |
| `tools/check_site.py` | re-derives every figure from the audio, checks links, favicon, canonical, deploy config, and that the wired tracks match the mods |
| `tools/sync_scores.py` | pulls the boss-theme scores from the sibling mod repositories |
| `site/` | the static site (committed; five section pages plus one page per track) |

## Tracks
Khemet: Sands of Ra (ambient), The Forgotten Pharaoh, Judgement of the Duat, The Barque of Ra, Coils of Apep.
Asgard: The Feast Hall (ambient), The Bound Wolf, Roots of Yggdrasil, Muspelheim Burns, Niflheim, Ragnarok.
Eight play in the mods today, one per boss; the other three are kept in the library.

## Build
```sh
pip install numpy pillow soundfile
PYTHONPATH=tools python3 tools/build.py            # renders only what changed (cached by score + engine hash)
PYTHONPATH=tools python3 tools/check_site.py
```
OGG is written with `soundfile` in 8192-frame chunks: one large write overflows libvorbis' stack on Windows.

## Deploy
Deploy-ready for Vercel and Shadw: root `vercel.json` (`framework` null, empty install and build, `outputDirectory` `site`, `cleanUrls`, `fluid`), a second `site/vercel.json` with `outputDirectory` `.`, a root `index.html` redirect, relative links only. Nothing here has been deployed.

## What is verified
Measured on the rendered audio: length, loudness, decoded peak (all below -1 dBFS), loop seam (all under 1.5). Tested in a real tModLoader server: the Khemet and Asgard mods load with these tracks inside. **Not verified:** how any track sounds to a listener, and what plays in a boss fight in a game client.
