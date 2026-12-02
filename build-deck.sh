#!/usr/bin/env bash
# Build the password-protected investor decks (EN + DE) from the iCloud
# source into ./invest-deck/ for GitHub Pages deployment.
#
#   invest-deck/index.html      English deck (encrypted)
#   invest-deck/de/index.html   German deck (encrypted)
#
# Only encrypted HTML is published. No PDF: this repository is public and a
# PDF would be downloadable without the access code.
#
# Usage: ./build-deck.sh
# Requires: node + npx (StatiCrypt is fetched on demand).

set -euo pipefail

VF_DIR="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Documents/VerticalFarming"
SRC_DIR="$VF_DIR/Financials/2026-10-12 OrbiFarm Investor Deck US/Fassung 50m"
SRC_EN="$SRC_DIR/OrbiFarm Investor Deck_Round EUR 13.0m at 50m.html"
SRC_DE="$SRC_DIR/OrbiFarm Investor Deck_Runde 13,0 Mio. EUR bei 50 Mio. EUR_DE.html"
PWFILE="$VF_DIR/Financials/2026-04-19 OrbiFarm Investor Deck HTML/.investor-password"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$REPO_DIR/invest-deck"

for f in "$SRC_EN" "$SRC_DE" "$PWFILE"; do
  if [ ! -f "$f" ]; then echo "ERROR: not found: $f" >&2; exit 1; fi
done

PASSWORD="$(tr -d '\r\n' < "$PWFILE")"
if [ -z "$PASSWORD" ]; then echo "ERROR: password file is empty" >&2; exit 1; fi

echo "==> Staging assets to $OUT_DIR"
mkdir -p "$OUT_DIR/images" "$OUT_DIR/de"
# Only the images actually referenced by the decks.
USED_IMAGES=(
  "hero-cover.png"
  "loop-principle.jpg"
  "pea-pilot.jpg"
  "pilot-installation.jpg"
  "jan-bredack.jpg"
  "jan-gerd-frerichs.jpg"
  "lara-pook.jpg"
)
# Remove stale files from a previous build so deletions propagate.
find "$OUT_DIR/images" -mindepth 1 -maxdepth 1 -delete
rm -f "$OUT_DIR"/*.pdf
for img in "${USED_IMAGES[@]}"; do
  cp "$SRC_DIR/images/$img" "$OUT_DIR/images/$img"
done
cp "$SRC_DIR/deck-stage.js" "$OUT_DIR/deck-stage.js"

echo "==> Encrypting HTML with StatiCrypt"
TMP="$(mktemp -d)"
mkdir -p "$TMP/en" "$TMP/de"
cp "$SRC_EN" "$TMP/en/index.html"
# The German deck lives one level deeper: point it at the shared assets.
sed -e 's#"images/#"../images/#g' -e 's#"deck-stage.js"#"../deck-stage.js"#g' "$SRC_DE" > "$TMP/de/index.html"
(
  # Same working directory for both runs, so both share one salt and the
  # "remember" token works across languages.
  cd "$TMP"
  STATICRYPT_PASSWORD="$PASSWORD" npx --yes staticrypt en/index.html \
    --short \
    --template-title "OrbiFarm® · Investor Access" \
    --template-instructions "Enter the access code shared with you by OrbiFarm to view the investor deck." \
    --template-button "Unlock Deck" \
    --template-placeholder "Access code" \
    --template-error "Incorrect code. Please verify with OrbiFarm." \
    --template-color-primary "#00c853" \
    --template-color-secondary "#080d0a" \
    --remember 7 \
    -d out-en
  STATICRYPT_PASSWORD="$PASSWORD" npx --yes staticrypt de/index.html \
    --short \
    --template-title "OrbiFarm® · Investoren-Zugang" \
    --template-instructions "Bitte geben Sie den Zugangscode ein, den Sie von OrbiFarm erhalten haben." \
    --template-button "Deck öffnen" \
    --template-placeholder "Zugangscode" \
    --template-error "Falscher Code. Bitte bei OrbiFarm nachfragen." \
    --template-remember "Angemeldet bleiben" \
    --template-color-primary "#00c853" \
    --template-color-secondary "#080d0a" \
    --remember 7 \
    -d out-de
)
cp "$(find "$TMP/out-en" -name index.html | head -1)" "$OUT_DIR/index.html"
cp "$(find "$TMP/out-de" -name index.html | head -1)" "$OUT_DIR/de/index.html"
rm -rf "$TMP"

echo "==> Done. Output: $OUT_DIR"
echo "   (source HTML stays in iCloud; never committed)"
