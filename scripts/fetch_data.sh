#!/usr/bin/env bash
# Download the raw inputs into data/raw/ and verify checksums. Files are stored read-only.
#   MetalLipoDB.csv   Zenodo 10.5281/zenodo.23084573 (canonical); fallback: the authors'
#                     GitHub repository at the commit used here. Both give the same MD5.
#   Lipophilicity.csv MoleculeNet (ChEMBL logD7.4), for Experiment E pretraining.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/organic

fetch() {  # fetch <dest> <md5> <url>...
  local dest="$1" md5="$2"; shift 2
  if [ -f "$dest" ] && [ "$(md5sum "$dest" | cut -d' ' -f1)" = "$md5" ]; then
    echo "ok (cached): $dest"; return 0
  fi
  for url in "$@"; do
    echo "trying $url"
    if curl -fsSL --retry 3 -o "$dest.part" "$url" && [ "$(md5sum "$dest.part" | cut -d' ' -f1)" = "$md5" ]; then
      mv "$dest.part" "$dest"; chmod 444 "$dest"
      echo "$md5  $(basename "$dest")" > "$dest.md5"
      echo "source: $url (fetched $(date -u +%F))" > "$(dirname "$dest")/PROVENANCE-$(basename "$dest").txt"
      echo "ok: $dest"; return 0
    fi
    rm -f "$dest.part"
  done
  echo "FAILED: could not fetch $dest with MD5 $md5" >&2; return 1
}

fetch data/raw/MetalLipoDB.csv 1e059644c5e16c42fe9b60cb293b9d55 \
  "https://zenodo.org/records/23084573/files/MetalLipoDB.csv?download=1" \
  "https://raw.githubusercontent.com/levakrasnovs/MetalLipoDB/d3e6ac7b7982ace684de1d89a8eedaf93fea994f/data/MetalLipoDB.csv"
fetch data/raw/organic/Lipophilicity.csv 85a0e1cb8b38b0dfc3f96ff47a57f0ab \
  "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"
