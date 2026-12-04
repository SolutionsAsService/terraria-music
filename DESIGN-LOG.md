# DESIGN-LOG: Terraria Music front-end

Run: DADA, Landing + Polish scope, Adaptive mode (the work serves players and modders). Bounded by the owner's "never stall" rule: two rounds at most, open items logged.
**Honest status:** the panel was one author writing the seats in turn, not independent agents, and no `scripts/pick_panel.py` or ledger import was run. S2 and S3 are therefore **not met**; this is an incomplete run in the DADA sense. The measurements below are real.

## Traversal plan
- Seed: Stance *a site is a thing you use* (the player is the point); Rules *one grid*, *real type scale*; Breaker *cut-paper collage* (Dada's own: labels glued over printed strips, rotated a fraction of a degree); counterpoint *legibility first* (Krug): the rotation is under half a degree, every target is at least 44 px.
- Inventory (every topic of the site): Khemet (5 tracks), Asgard (6), a score format page, an about/measured page, one page per track (11).
- Form chosen: **the wall**, one composed figure: every track is a tape (play button, label, its own printed spectrogram) on one two-column grid. Each tape is a link to its page and a working player, so the first screen both says what the site holds and does its job.
- Frontier at start: hero form, mobile first-screen version, strip legibility, playhead, track pages, measured-vs-unverified page.

## Moves
| | Move | Result |
|---|---|---|
| M1 | Wall as hero (BREAK: collage poster instead of a card grid) | complete at 1280 x 800 |
| M2 | Mobile first-screen version: hide lede and brand text, single-line tapes of 44 px | wall bottom 762 px at 375 x 812 (was 952) |
| M3 | Strip contrast: floor 48 to 42 dB, exponent 1.3 to 0.8 | strips read as ink, not as paper with scratches |
| M4 | Player: one audio element, tape toggles, strip click and arrow keys seek, playhead | in the pane, 2.5 s after pressing play the playhead was at 7.8 percent and `aria-pressed` true |

## Panel reports (single voice, R0 and R1)
- Formalist: strips are strong; the poster title carries the page. PASS.
- Evidence: first screen measured at both sizes (see Compliance). Wall complete at 1280 x 800 (bottom about 680 px) and at 375 x 812 (762 px); no sideways scroll (scrollWidth 375). PASS.
- Usability: from the first screen alone one can name the site, both games and play a track in one tap; tapes are 44 px tall minimum. PASS.
- Provocateur: the hero claims "11 tracks, 8:07 of loops": both figures are computed (`figures.json`) and re-derived by `check_site.py`. PASS. Objection: the strip is a picture of loudness by pitch and time, not "what it sounds like"; the About page says what is unverified. ADAPT: text added.

## Anchor ledger
Stance *a site is a thing you use* KEEP; Breaker *cut-paper collage* KEEP (survived: rotation hurting legibility, measured as under half a degree); counterpoint *legibility first* KEEP.

## Compliance
- Run type Landing + Polish stated. Landing summarises every topic: yes (both games, 11 tracks, links to scores and about).
- First screen: 1280 x 800 bottom edge about 680 px; 375 x 812 bottom edge 762 px; no sideways scroll. Measured with `getBoundingClientRect` in the browser pane after the last CSS edit.
- Figures re-measured by `tools/check_site.py` after the last build.
- Not done: independent critics, ledger import, a human grade, a listening test, a screen-reader pass, dark-mode page theme (the favicon has one; the page is light only, declared with `color-scheme: light`).

## Open items
Dark page theme; per-track "play next" queue; MP3 fallback for old Safari (needs ffmpeg); biome and event tracks for both games.
