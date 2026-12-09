#!/usr/bin/env bash
# Downloads the MITOS2 reference DBs (Zenodo record 4284483) into $1 (default data/db).
#   refseq89m = Metazoa (default) · refseq89f = Fungi · refseq89o = other eukaryotes
# Usage: scripts/get_db.sh [dest_dir] [refseq89m refseq89f ...]
set -euo pipefail
DEST="${1:-data/db}"; shift || true
DBS=("${@:-refseq89m}")
mkdir -p "$DEST"
for db in "${DBS[@]}"; do
  if [ -d "$DEST/$db/featureProt" ]; then echo "$db already present"; continue; fi
  url="https://zenodo.org/records/4284483/files/${db}.tar.bz2"
  echo "Downloading $url"
  tmp="$(mktemp -d)"
  curl -fsSL --retry 3 -o "$tmp/$db.tar.bz2" "$url"
  tar -xjf "$tmp/$db.tar.bz2" -C "$tmp"
  src="$(dirname "$(find "$tmp" -type d -name featureProt | head -1)")"
  mv "$src" "$DEST/$db"
  rm -rf "$tmp"
  echo "OK: $DEST/$db"
done
