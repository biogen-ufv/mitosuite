#!/usr/bin/env bash
# Builds a reference DB from the CURRENT NCBI RefSeq release (mitochondrion), Metazoa only,
# REVIEWED records only, with the tRNA/rRNA CMs copied from refseq89m.
# Benchmark (15 genomes from genera absent from refseq89): exact CDS 68.7% -> 71.6%,
# mean error 3.7 -> 3.0 bp; on well-sampled groups it ties with refseq89m.
# Usage: scripts/build_refseq_db.sh [dest_dir=data/db] [cm_source=<dest>/refseq89m]
set -euo pipefail
DEST="${1:-data/db}"
CMSRC="${2:-$DEST/refseq89m}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[ -d "$CMSRC/ncRNA" ] || "$HERE/scripts/get_db.sh" "$(dirname "$CMSRC")" "$(basename "$CMSRC")"
base=https://ftp.ncbi.nlm.nih.gov/refseq/release
rel="$(curl -fsS "$base/RELEASE_NUMBER")"
out="$DEST/refseq${rel}rev_m"
if [ -d "$out/featureProt" ]; then echo "$out already exists"; exit 0; fi
tmp="$DEST/.download"; mkdir -p "$tmp"
echo "RefSeq release $rel: downloading mitochondrion.1.genomic.gbff.gz (~400 MB; resumes if interrupted)"
until curl -fsS -C - --retry 5 -o "$tmp/mito.gbff.gz" "$base/mitochondrion/mitochondrion.1.genomic.gbff.gz"; do
  echo "interrupted; resuming in 10 s"; sleep 10
done
gzip -t "$tmp/mito.gbff.gz"
cd "$HERE"
python -m ringmap build-db "$tmp/mito.gbff.gz" -o "$out" --cm-from "$CMSRC" --taxon Metazoa
rm -rf "$tmp"
echo "OK: $out (it becomes the default DB in the interface)"
