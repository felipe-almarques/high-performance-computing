#!/bin/bash
# -----------------------------------------------------------------------------
# Passo 1a (nó de login, leve): prepara o Spack e concretiza o ambiente,
# SEM compilar nada (a compilação roda depois em job PBS: pbs/spack_install.pbs).
#   - clona o Spack (tag fixa) em $HOME
#   - registra a versão do rdma-core do sistema (o Spack compila a mesma, 48.0)
#   - concretiza o ambiente -> gera spack/spack.lock
#
#   bash scripts/01_spack_setup.sh > results/spack_setup.log 2>&1
# -----------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "$0")/../env.sh"

# O cluster tem só o runtime do rdma-core (sem rdma-core-devel): o Spack compila
# a mesma versão (48.0) a partir do overlay spack/repo/spack_repo/ativ1.
echo "rdma-core do sistema: $(rpm -q rdma-core rdma-core-devel | tr '\n' ' ')"

if [ ! -d "$SPACK_ROOT" ]; then
  git clone --depth=2 --branch "$SPACK_VERSION" https://github.com/spack/spack.git "$SPACK_ROOT"
fi
source "$SPACK_ROOT/share/spack/setup-env.sh"
echo "spack: $(spack --version)"

spack env activate -d "$SPACK_ENV_DIR"
spack repo list

# Concretização (1 núcleo; a 1ª execução também instala o clingo do bootstrap)
spack concretize --force --fresh
spack spec -lINt > "$ATIV1_DIR/results/spack_spec.txt"
cat "$ATIV1_DIR/results/spack_spec.txt"

echo "OK. Próximo passo: qsub pbs/spack_install.pbs"
