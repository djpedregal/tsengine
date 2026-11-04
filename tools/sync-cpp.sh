#!/usr/bin/env bash
# Copies the canonical C++ core from the parent directory into src/. Run this
# after any change to ../*.{h,cpp} instead of hand editing the copies under
# src/: fix the originals in .. and re-sync, never fork.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

FILES=(
  tfcommon.h tfcommon.cpp
  modelspec.h modelspec.cpp
  auxtf.h auxtf.cpp
  modeltf.h modeltf.cpp
  qnpp.h qnpp.cpp
  autoarima.h autoarima.cpp
  hannanrissanen.h hannanrissanen.cpp
  modelets.h modelets.cpp
)

for f in "${FILES[@]}"; do
  cp "../$f" "src/$f"
  echo "synced src/$f"
done
