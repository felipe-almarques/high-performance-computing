#!/bin/bash
# -----------------------------------------------------------------------------
# Baixa as matrizes da SuiteSparse (formato Matrix Market) listadas em
# matrices.txt (ou no arquivo dado) para $MATRIX_DIR/<Nome>/<Nome>.mtx.
#   bash scripts/get_matrices.sh [lista.txt]
# -----------------------------------------------------------------------------
set -uo pipefail
source "$(dirname "$0")/../env.sh"
LIST="$(realpath "${1:-$TF_DIR/matrices.txt}")"
mkdir -p "$MATRIX_DIR"
cd "$MATRIX_DIR" || exit 1
while read -r gm; do
  gm="${gm%$'\r'}"
  [[ -z "$gm" || "$gm" == \#* ]] && continue
  name="${gm#*/}"
  if [ -f "$name/$name.mtx" ]; then
    echo "já existe: $gm"
    continue
  fi
  if curl -sSL --fail --retry 3 -o "$name.tar.gz" "https://sparse.tamu.edu/MM/$gm.tar.gz" &&
     tar xzf "$name.tar.gz"; then
    rm -f "$name.tar.gz"
    echo "baixada: $gm ($(du -sh "$name/$name.mtx" | cut -f1)) $(head -1 "$name/$name.mtx")"
  else
    rm -f "$name.tar.gz"
    echo "FALHOU: $gm"
  fi
done < "$LIST"
