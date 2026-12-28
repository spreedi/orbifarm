# OrbiFarm website

Static site for https://orbi.farm, served by GitHub Pages from `main`. No framework and no build step: each page is one HTML file with its own CSS and JS. This repository is public.

## Languages
- Every text change goes into English and German.
- `index.html`, `invest.html` and `press.html` use `data-i18n` keys with a dictionary in the same file. The static markup repeats the English text, so change it together with the dictionary.
- `technology.html`, `joint-venture-dot.html`, `privacy.html` and `404.html` hold both languages in the markup, in `data-lang="en"` / `data-lang="de"` elements.
- `technology-film.html` keeps its texts as `[de, en]` pairs, German first.

## Content rules
- No financial figures on `invest.html`, including its structured data.
- No emojis, text arrows or dashes as punctuation in copy.
- The rack farm chapter of the film shows established technology, not OrbiFarm.

## Things that must stay in step
- The homepage calculator (`index.html`) and `OrbiFarm_Calculation_Tool.html` each have their own `calculate()` and crop data. Change both.
- `assets/loop-3d-module.js` is loaded by `index.html` and `technology-film.html` with `?v=N`. Raise N in both when the module changes.
- When a page is added or changed, update `sitemap.xml`.

## Do not edit by hand
- `invest-deck/`: encrypted output of `build-deck.sh`, which only runs on the owner's Mac. Never commit deck sources, PDFs of the deck or the access code.
- `press-data.json`: a workflow fetches articles every Monday and pushes straight to `main`.
- `assets/vendor/three/`: self-hosted three.js r161.

## Checking a change
Serve with `python3 -m http.server` and check the page in both languages, on desktop and phone widths.
