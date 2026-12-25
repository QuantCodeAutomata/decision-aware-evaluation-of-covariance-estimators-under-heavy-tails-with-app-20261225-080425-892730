#!/usr/bin/env bash
# Run the tests and every experiment; results are written to results/.
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest
for i in 1 2 3 4 5 6 7 8 9 10; do
    python -m "exp.exp${i}"
done
