#!/usr/bin/env bash
# Generate all paper figures from a single checkpoint.
# Usage:
#   bash run_all.sh [CKPT_PATH] [OUT_DIR]
# Both arguments are optional; defaults assume you are running from the repo
# root and the CHNCI run is at runs/CHNCI/full/last_joint.pt.

set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
CKPT="${1:-$DIR/../runs/CHNCI/full/last_joint.pt}"
OUT="${2:-$DIR/_outputs/CHNCI}"

mkdir -p "$OUT"
PY="${PYTHON:-python}"

echo "[run_all] CKPT=$CKPT"
echo "[run_all] OUT=$OUT"
$PY "$DIR/fig02_subspace_orthogonality.py"    --ckpt "$CKPT" --out "$OUT/fig02_subspace.pdf"
$PY "$DIR/fig02b_projection_alpha_vs_full.py" --ckpt "$CKPT" --out "$OUT/fig02b_projection.pdf"
$PY "$DIR/fig03_jump_heatmap.py"              --ckpt "$CKPT" --out "$OUT/fig03_jump_heatmap.pdf"
$PY "$DIR/fig04_jump_self_consistency.py"     --ckpt "$CKPT" --out "$OUT/fig04_jump_self.pdf"
$PY "$DIR/fig05_topic_word_flip.py"           --ckpt "$CKPT" --out "$OUT/fig05_word_flip.pdf"
$PY "$DIR/fig07_cognition_strength.py"        --ckpt "$CKPT" --out "$OUT/fig07_cog_strength.pdf"
$PY "$DIR/fig07b_cognition_trajectory.py"     --ckpt "$CKPT" --out "$OUT/fig07b_cog_trajectory.pdf"
$PY "$DIR/fig08_doc_residual_case.py"         --ckpt "$CKPT" --out "$OUT/fig08_doc_residual.pdf"

echo "[run_all] all figures written to $OUT"
