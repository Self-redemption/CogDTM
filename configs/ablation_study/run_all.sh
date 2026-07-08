#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$ROOT/CHNCI/run_all.sh"
bash "$ROOT/CrisisLexT26/run_all.sh"
bash "$ROOT/comment/run_all.sh"
