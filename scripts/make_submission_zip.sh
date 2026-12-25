#!/usr/bin/env bash
# Zips the repository for submission: code, data, artifacts, logs, predictions and reports;
# no virtual environment, git history or bytecode caches.
set -euo pipefail

cd "$(dirname "$0")/.."
name="${1:-vaidh_submission.zip}"
rm -f "$name"
zip -r -q "$name" . \
  -x ".venv/*" ".git/*" "*__pycache__/*" "*.pyc" ".DS_Store" "*/.DS_Store" "$name" "*.zip"
listing="$(unzip -l "$name")"
for folder in artifacts logs predictions reports; do
  grep -q " $folder/" <<< "$listing" || { echo "missing $folder/ in $name" >&2; exit 1; }
done
echo "wrote $name ($(du -h "$name" | cut -f1))"
