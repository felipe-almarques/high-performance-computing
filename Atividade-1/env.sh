# -----------------------------------------------------------------------------
# Atividade 1 - configuração comum (sourced por todos os scripts e jobs PBS)
#
# Uso:  source env.sh   (a partir da raiz da Atividade-1 no Lovelace)
# -----------------------------------------------------------------------------

# Raiz da atividade (diretório onde este arquivo está)
export ATIV1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Versões (mantidas idênticas no host e no contêiner) ----------------------
export SPACK_VERSION="v1.2.2"          # release estável do Spack
export MPICH_VERSION="5.0.2"           # última versão estável do MPICH
# (UCX_PKG_VERSION, e não UCX_VERSION: o UCX lê toda variável UCX_* como opção
# própria e avisaria "unused environment variable" em todos os logs)
export UCX_PKG_VERSION="1.23.0"        # mesma versão de UCX no host e no contêiner
export OSU_VERSION="7.5.3"             # última versão estável dos OSU Micro-Benchmarks

# --- Spack isolado no espaço do usuário ---------------------------------------
# Usamos um clone próprio do Spack (não o módulo `spack` do CENAPAD, que é
# configurado para a toolchain Intel) e desligamos as configurações de
# usuário/sistema para que a instalação dependa só do spack.yaml versionado.
export SPACK_ROOT="$HOME/spack-${SPACK_VERSION}"
export SPACK_DISABLE_LOCAL_CONFIG=true
export SPACK_USER_CACHE_PATH="$HOME/.cache/spack-ativ1"
export SPACK_ENV_DIR="$ATIV1_DIR/spack"

# --- Apptainer (recomendações do CENAPAD) -------------------------------------
# Imagens .sif/.def ficam no $HOME; cache em /work; TMPDIR em /tmp (nunca /work).
export APPTAINER_MODULE="apptainer/1.5.0"
export SIF_DIR="$HOME/containers"
export SIF="$SIF_DIR/osu-mpich${MPICH_VERSION}-ucx${UCX_PKG_VERSION}.sif"
export APPTAINER_CACHEDIR="/work/$USER/.apptainer/cache"
export APPTAINER_TMPDIR="/tmp/$USER-apptainer"

# Caminho dos binários OSU dentro do contêiner (prefixo da receita HPCCM)
export OSU_CTR_DIR="/usr/local/osu/libexec/osu-micro-benchmarks/mpi/pt2pt"

# --- Rede ---------------------------------------------------------------------
# HCA/porta InfiniBand usada pelo UCX (confirmada pelo probe; ver README).
export IB_DEV="${IB_DEV:-mlx5_0:1}"

# Paralelismo de compilação no nó de login (compartilhado): mantenha baixo.
export LOGIN_BUILD_JOBS="${LOGIN_BUILD_JOBS:-4}"
