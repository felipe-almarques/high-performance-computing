# -----------------------------------------------------------------------------
# Atividade 2 - configuração comum (sourced pelos scripts e jobs PBS)
#
# Uso:  source env.sh   (a partir da raiz da Atividade-2 no Lovelace)
# -----------------------------------------------------------------------------
export ATIV2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Spack (mesmo clone da Atividade 1, ambiente próprio) ----------------------
export SPACK_VERSION="v1.2.2"
export SPACK_ROOT="$HOME/spack-${SPACK_VERSION}"
export SPACK_DISABLE_LOCAL_CONFIG=true
export SPACK_USER_CACHE_PATH="$HOME/.cache/spack-ativ1"
export SPACK_ENV_DIR="$ATIV2_DIR/spack"

# --- Build / execução -----------------------------------------------------------
export BUILD_DIR="$ATIV2_DIR/build"
export MATMUL_BIN="$BUILD_DIR/matmul"
# Cache das matrizes de referência (double) usadas na verificação completa.
export MATMUL_REF_DIR="/work/$USER/matmul_ref"

# HCA InfiniBand usada pelo UCX (ver Atividade 1)
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-mlx5_0:1}"

# Ativa o ambiente Spack (MPICH + OpenBLAS + CMake) no shell atual.
ativ2_activate() {
  source "$SPACK_ROOT/share/spack/setup-env.sh"
  spack env activate -d "$SPACK_ENV_DIR"
}
