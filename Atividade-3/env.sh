# Ambiente da Atividade 3 no Lovelace (CENAPAD-SP): source env.sh
export ATIV3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Módulos do cluster: GCC 12.2.0 (OpenMP 4.5+), CMake 3.31.8 e CUDA 12.8
[ -z "$(type -t module)" ] && source /etc/profile > /dev/null 2>&1
module load gcc/12.2.0 cmake/3.31.8-gcc-12.2.0 cuda/12.8.1 > /dev/null 2>&1

# Cache da referência sequencial (compartilhado entre os jobs de CPU e GPU)
export JACOBI_REF_DIR="$ATIV3_DIR/ref"
