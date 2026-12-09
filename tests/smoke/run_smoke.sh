#!/bin/sh
# Smoke test of MitoSuite in a headless browser (Playwright): every analysis module is opened,
# fed real genomes (tests/smoke/data), its buttons and tabs are clicked and every PNG/SVG download
# is checked. Exits 1 when a module shows an exception/error or a download is broken.
#   tests/smoke/run_smoke.sh                 # all modules, files uploaded in each module
#   tests/smoke/run_smoke.sh --ws=aves5.gb   # same, genomes taken from the workspace
#   tests/smoke/run_smoke.sh qgo report      # some modules only
# Run it after every rebuild (docker compose build && docker compose up -d).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${SMOKE_OUT:-/tmp/mitosuite_smoke}
mkdir -p "$OUT"
MODULES="$*"
[ -z "$MODULES" ] && MODULES="viewer order spacer rrna trna repeats qmgr qgo crexlike protein mauve basicstats dfam report diversity"
case "$1" in --ws=*) [ "$#" -eq 1 ] && MODULES="$1 viewer order spacer trna qmgr qgo crexlike protein mauve basicstats report diversity";; esac
docker run --rm --network mitosuite_default -v "$HERE":/pw:ro -v "$HERE/data":/data:ro -v "$OUT":/out \
  mcr.microsoft.com/playwright/python:v1.49.1-jammy \
  sh -c "pip install -q playwright==1.49.1 >/dev/null 2>&1; python /pw/drive.py $MODULES"
