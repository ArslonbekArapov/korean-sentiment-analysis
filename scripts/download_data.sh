#!/usr/bin/env bash
# Downloads NSMC (Naver Sentiment Movie Corpus, CC0 1.0) from the official GitHub repo.
set -euo pipefail
mkdir -p data/raw
for f in ratings_train.txt ratings_test.txt; do
  if [ ! -s "data/raw/$f" ]; then
    curl -fsSL -o "data/raw/$f" "https://raw.githubusercontent.com/e9t/nsmc/master/$f"
  fi
done
wc -l data/raw/*.txt
