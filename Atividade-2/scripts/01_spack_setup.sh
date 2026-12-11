#!/bin/bash
# -----------------------------------------------------------------------------
# Passo 1a (nó de login, leve): concretiza o ambiente Spack da Atividade 2,
# SEM compilar nada (a instalação roda depois em job PBS: pbs/spack_install.pbs).
# Usa o mesmo clone do Spack da Atividade 1 (clonado aqui se ainda não existir).
#
#   bash scripts/01_spack_setup.sh > results/spack_setup.log 2>&1
# -----------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "$0")/../env.sh"

if [ ! -d "$SPACK_ROOT" ]; then
  git clone --depth=2 --branch "$SPACK_VERSION" https://github.com/spack/spack.git "$SPACK_ROOT"
fi
ativ2_activate
echo "spack: $(spack --version)"
spack repo list

spack concretize --force
spack spec -lIt > "$ATIV2_DIR/results/spack_spec.txt"
cat "$ATIV2_DIR/results/spack_spec.txt"
echo "OK. Próximo passo: qsub pbs/spack_install.pbs"
