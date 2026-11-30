#!/bin/bash
# Downloads the datasets from the GitHub release into data/ and verifies them.
# usage: bash scripts/get_data.sh            (all files)
#        bash scripts/get_data.sh glove_300d covtype_d54 blobs_1m_d50   (only these)
# Files over 2 GiB are stored as .partNN pieces and joined here.
# Everything except glove/covtype can also be regenerated with ./gen_data (see README).
set -e
REPO=AmanMalik2004/Kmeans-parallel
TAG=${TAG:-data-v1}
BASE=https://github.com/$REPO/releases/download/$TAG
mkdir -p data
cd data

curl -fsSL -o SHA256SUMS "$BASE/SHA256SUMS"
curl -fsSL -o ASSETS "$BASE/ASSETS"   # one asset name per line

for a in $(cat ASSETS); do
    stem=${a%%.*}
    if [ $# -gt 0 ]; then
        match=0; for s in "$@"; do [ "$stem" = "$s" ] && match=1; done
        [ $match = 1 ] || continue
    fi
    if [ -s "$a" ]; then echo "have $a"; continue; fi
    echo "get  $a"
    curl -fL --retry 3 -o "$a" "$BASE/$a"
done

# join split files: name.bin.part00, name.bin.part01, ... -> name.bin
for first in *.part00; do
    [ -e "$first" ] || continue
    target=${first%.part00}
    if [ ! -s "$target" ]; then
        echo "join $target"
        cat "$target".part?? > "$target"
    fi
    rm -f "$target".part??
done

# verify whatever we have
grep -E " ($(ls | grep -vE '^(SHA256SUMS|ASSETS)$' | paste -sd'|'))$" SHA256SUMS | sha256sum -c -
