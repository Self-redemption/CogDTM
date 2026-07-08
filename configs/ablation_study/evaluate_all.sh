#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$ROOT/CHNCI/evaluate_all.sh"
bash "$ROOT/CrisisLexT26/evaluate_all.sh"
bash "$ROOT/comment/evaluate_all.sh"
