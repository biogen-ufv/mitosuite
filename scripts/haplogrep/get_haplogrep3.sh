#!/usr/bin/env bash
# Installs HaploGrep 3 (MIT; Schönherr et al. 2023, NAR 51:W263) and the PhyloTree Build 17 tree
# (rCRS, van Oven 2015) used by the Geographic Origin / haplogroup page.
#   bash scripts/haplogrep/get_haplogrep3.sh [data/haplogrep3]
# Needs curl, tar and java (the MitoSuite image has java); run it on the host or in the container.
set -euo pipefail
DEST="${1:-data/haplogrep3}"
VERSION=3.3.2
SHA256=957165143ddd7d6ad9f34cc3af56b784fc236081e031c99bea4a574d6ad70959
TREE=phylotree-rcrs@17.3
URL="https://github.com/genepi/haplogrep3/releases/download/v${VERSION}/haplogrep3-${VERSION}-linux.tar.gz"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -o "$tmp/hg.tar.gz" "$URL"
echo "${SHA256}  $tmp/hg.tar.gz" | sha256sum -c -
mkdir -p "$tmp/x" "$DEST"
tar xzf "$tmp/hg.tar.gz" -C "$tmp/x" haplogrep3.jar LICENSE haplogrep3.yaml
cp "$tmp/x/haplogrep3.jar" "$tmp/x/LICENSE" "$DEST/"
cat > "$DEST/haplogrep3.yaml" <<YAML
repositories:
  - https://raw.githubusercontent.com/genepi/haplogrep-trees/main/trees.json

phylotrees:
- ${TREE}
YAML
(cd "$DEST" && java -jar haplogrep3.jar install-tree "$TREE")
rm -f "$DEST"/trees/*/*/package.zip
echo "HaploGrep ${VERSION} with ${TREE} installed in ${DEST}"
