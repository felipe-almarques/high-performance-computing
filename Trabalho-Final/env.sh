# -----------------------------------------------------------------------------
# Trabalho final - configuração comum (sourced pelos scripts e jobs PBS)
#
# Uso:  source env.sh && tf_activate   (a partir da raiz do Trabalho-Final)
# -----------------------------------------------------------------------------
export TF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Spack: mesmo clone e mesmas especificações das Atividades 1 e 2 ------------
export SPACK_VERSION="v1.2.2"
export SPACK_ROOT="$HOME/spack-${SPACK_VERSION}"
export SPACK_DISABLE_LOCAL_CONFIG=true
export SPACK_USER_CACHE_PATH="$HOME/.cache/spack-ativ1"
export SPACK_ENV_DIR="$TF_DIR/spack"

# --- Build, matrizes e execução ------------------------------------------------
export BUILD_DIR="$TF_DIR/build"
export CG_BIN="$BUILD_DIR/cg_bell"
# Matrizes da SuiteSparse (baixadas por scripts/get_matrices.sh)
export MATRIX_DIR="${MATRIX_DIR:-/work/$USER/suitesparse}"

# HCA InfiniBand usada pelo UCX (ver Atividade 1)
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-mlx5_0:1}"
# Transportes do UCX: memória compartilhada (sysv/posix + CMA) dentro do nó e
# UD (InfiniBand) entre nós. Na seleção padrão, o UCX divide toda mensagem
# intra-nó acima de ~10 KB entre o CMA e a própria placa InfiniBand (loopback);
# com 48 processos por nó a placa vira gargalo (~0,5 GB/s por processo, ver
# results/mpibench*.txt e o relatório). Com RC/DC a placa volta a ser usada.
# Esta é a seleção padrão de todos os experimentos.
export UCX_TLS="${UCX_TLS:-self,sm,ud_x}"
# Entre nós com muitos processos, o UD tem latência maior que o RC (reduções e
# mensagens pequenas). Melhor seleção medida para vários nós (plano multi128rc):
#   export UCX_TLS=self,sm,rc_x UCX_MAX_RNDV_LANES=1 UCX_CMA_BW=100000MBs
# (RC entre nós; uma única via de rendezvous, o CMA, dentro do nó).
# threads OpenMP fixadas nos núcleos atribuídos a cada processo
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# Ativa o ambiente Spack (MPICH + OpenBLAS + CMake) no shell atual.
tf_activate() {
  source "$SPACK_ROOT/share/spack/setup-env.sh"
  spack env activate -d "$SPACK_ENV_DIR"
}
