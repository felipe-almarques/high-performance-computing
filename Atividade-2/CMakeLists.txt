# -----------------------------------------------------------------------------
# Atividade 2 - multiplicação de matrizes em blocos (serial, MPI, MPI + OpenBLAS)
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j 4
#   ctest --test-dir build --output-on-failure      # testes de corretude (MPI)
#
# Dependências: compilador C11, MPI (MPICH do Spack) e OpenBLAS (cblas.h).
# Com o ambiente Spack ativado (source env.sh; ativ2_activate), MPI e OpenBLAS
# são encontrados pela view do ambiente (CMAKE_PREFIX_PATH).
# -----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.18)
project(matmul_blocks LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Tipo de build" FORCE)
endif()

# Arquitetura alvo do kernel sem BLAS. znver1 = mesmo alvo do Spack (GCC 8.5 não
# tem znver2/znver3) e roda em todos os nós AMD EPYC do Lovelace.
set(MATMUL_ARCH "znver1" CACHE STRING "Valor de -march/-mtune")

find_package(MPI REQUIRED COMPONENTS C)

find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas REQUIRED)
find_library(OPENBLAS_LIBRARY NAMES openblas REQUIRED)
message(STATUS "OpenBLAS: ${OPENBLAS_LIBRARY} (cblas.h em ${CBLAS_INCLUDE_DIR})")

add_executable(matmul
  src/main.c
  src/options.c
  src/grid.c
  src/matrix.c
  src/kernels.c
  src/summa.c
  src/verify.c)
target_include_directories(matmul PRIVATE ${CBLAS_INCLUDE_DIR})
target_link_libraries(matmul PRIVATE MPI::MPI_C ${OPENBLAS_LIBRARY} m)
target_compile_options(matmul PRIVATE -Wall -Wextra
  $<$<CONFIG:Release>:-O3 -march=${MATMUL_ARCH} -mtune=${MATMUL_ARCH}>)

# -----------------------------------------------------------------------------
# Testes de corretude: tamanhos que não são múltiplos da grade nem do bloco,
# grades não quadradas e as três versões, sempre com verificação completa.
# -----------------------------------------------------------------------------
enable_testing()
set(MATMUL_TEST_PROCS 4 CACHE STRING "Processos MPI usados nos testes")
function(matmul_test name procs)
  add_test(NAME ${name}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${procs}
                   $<TARGET_FILE:matmul> --reps 1 --warmup 0 --verify full ${ARGN})
endfunction()
matmul_test(serial_n257_b32        1 -v serial -n 257 -b 32)
matmul_test(mpi_p1_n300_b64        1 -v mpi    -n 300 -b 64)
matmul_test(mpi_p4_n257_b16        ${MATMUL_TEST_PROCS} -v mpi  -n 257 -b 16)
matmul_test(mpi_p4_n301_b1000      ${MATMUL_TEST_PROCS} -v mpi  -n 301 -b 1000)
matmul_test(mpi_p4_grid4x1_n203    ${MATMUL_TEST_PROCS} -v mpi  -n 203 -b 13 -g 4x1)
matmul_test(blas_p4_n511_b64       ${MATMUL_TEST_PROCS} -v blas -n 511 -b 64)
matmul_test(blas_p4_grid1x4_n333   ${MATMUL_TEST_PROCS} -v blas -n 333 -b 50 -g 1x4)
matmul_test(blas_p3_n500_b7        3 -v blas -n 500 -b 7)
matmul_test(freivalds_p4_n400      ${MATMUL_TEST_PROCS} -v blas -n 400 -b 64 --verify freivalds)
