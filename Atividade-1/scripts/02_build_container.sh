#!/bin/bash
# -----------------------------------------------------------------------------
# Passo 2: constrói a imagem Apptainer a partir do .def gerado pelo HPCCM.
#
# Segue a orientação do CENAPAD (imagens são construídas na lovelace antes da
# submissão; .sif/.def no $HOME; cache em /work; APPTAINER_TMPDIR em /tmp).
# Para não prejudicar os demais usuários do nó de login compartilhado:
#   - a receita compila com `make -j4` (USERARG jobs=4)
#   - o build roda com prioridade mínima (nice -n 19 / ionice classe idle)
#
#   bash scripts/02_build_container.sh 2>&1 | tee results/container_build.log
# -----------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "$0")/../env.sh"
module load "$APPTAINER_MODULE"

mkdir -p "$SIF_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT

DEF="$ATIV1_DIR/container/osu_mpich_ucx.def"
cp "$DEF" "$SIF_DIR/"            # cópia do .def ao lado da imagem (boa prática)

apptainer --version
echo "Início: $(date -Is)"
nice -n 19 ionice -c 3 apptainer build --fakeroot "$SIF" "$DEF"
echo "Fim: $(date -Is)"

ls -lh "$SIF"
sha256sum "$SIF" | tee "$ATIV1_DIR/results/sif.sha256"
apptainer inspect "$SIF"
apptainer exec "$SIF" mpichversion
apptainer exec "$SIF" ucx_info -v
