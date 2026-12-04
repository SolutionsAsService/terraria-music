# CLAUDE.md

## Credit (owner rule)
All work is credited only to **SolutionsAsService**: author and committer `SolutionsAsService <152567394+SolutionsAsService@users.noreply.github.com>`, set via `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL` in the same command as every commit. No `Co-Authored-By`, no tool credit. Push to `main`.

## How this repository works
- `site/` is **generated** by `tools/build.py` from `scores/`; edit the scores, `tools/build.py` or `site/style.css` / `site/player.js`, never the generated pages, audio or strips.
- Scores of the boss themes are copies of `content/music/*.json` in `terraria-khemet` and `terraria-asgard`; change them there (the mods must render the same score), then `python3 tools/sync_scores.py`.
- `tools/gdmusic/` is vendored from `gdada/tools/music/gdmusic`; do not hand-edit it.
- Before committing: `PYTHONPATH=tools python3 tools/build.py` then `PYTHONPATH=tools python3 tools/check_site.py`.
- Deploy-ready, never deployed by the agent: root and `site/` `vercel.json` (with `fluid`), root redirect, relative links, favicon with a dark variant on every page. Domain `https://terraria-music.shadw.app/`.
- Say what is verified: numbers are measured on audio; how it sounds, or plays in the game, is unverified until a person has heard it.
