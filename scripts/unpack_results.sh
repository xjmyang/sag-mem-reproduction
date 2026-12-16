#!/usr/bin/env bash
# Decompress results/**/run.jsonl.gz -> run.jsonl (the report scripts read the plain .jsonl).
set -euo pipefail
cd "$(dirname "$0")/.."
find results -name 'run.jsonl.gz' | while read -r f; do gunzip -kf "$f"; done
echo "unpacked: $(find results -name run.jsonl | wc -l) files"
