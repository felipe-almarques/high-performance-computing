# -----------------------------------------------------------------------------
# Trabalho final - Gradiente Conjugado distribuído com Block ELLPACK
#
#   source env.sh && tf_activate          # MPICH + OpenBLAS + CMake (Spack)
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j 8
#   ctest --test-dir build --output-on-failure   # testes (até 4 processos MPI)
#
# Dependências: compilador C11 com OpenMP, MPI (MPICH do Spack) e, opcional,
# OpenBLAS (CBLAS) para o kernel --kernel blas.
# -----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.18)
project(cg_bell LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Tipo de build" FORCE)
endif()
# znver1: mesmo alvo do Spack (GCC 8.5 não tem znver3); roda em todos os nós EPYC
set(CG_ARCH "znver1" CACHE STRING "Valor de -march/-mtune")
option(CG_USE_BLAS "Compila o kernel --kernel blas (OpenBLAS/CBLAS)" ON)

find_package(MPI REQUIRED COMPONENTS C)
find_package(OpenMP REQUIRED COMPONENTS C)

add_executable(cg_bell
  src/main.c src/options.c src/matrix.c src/reorder.c src/bell.c src/dist.c src/solver.c)
target_link_libraries(cg_bell PRIVATE MPI::MPI_C OpenMP::OpenMP_C m)
target_compile_options(cg_bell PRIVATE -Wall -Wextra
  $<$<CONFIG:Release>:-O3 -march=${CG_ARCH} -mtune=${CG_ARCH}>)

if(CG_USE_BLAS)
  find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
  find_library(OPENBLAS_LIBRARY NAMES openblas)
  if(CBLAS_INCLUDE_DIR AND OPENBLAS_LIBRARY)
    message(STATUS "OpenBLAS: ${OPENBLAS_LIBRARY}")
    target_include_directories(cg_bell PRIVATE ${CBLAS_INCLUDE_DIR})
    target_link_libraries(cg_bell PRIVATE ${OPENBLAS_LIBRARY})
    target_compile_definitions(cg_bell PRIVATE HAVE_CBLAS)
  else()
    message(WARNING "OpenBLAS não encontrado: --kernel blas desabilitado")
  endif()
endif()

# -----------------------------------------------------------------------------
# Testes: a mesma matriz SPD guardada de três formas (metade inferior, metade
# superior, completa), arquivo inválido, matrizes geradas, tamanhos que não são
# múltiplos do bloco, 1 a 4 processos e todas as opções. Cada execução valida a
# solução (resíduo verdadeiro <= 10 tol e SpMV BELL == SpMV CSR).
# -----------------------------------------------------------------------------
enable_testing()
set(TDATA ${CMAKE_SOURCE_DIR}/tests/data)
function(cg_test name procs)
  add_test(NAME ${name}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${procs}
                   $<TARGET_FILE:cg_bell> -r 1 -t 1 --tol 1e-10 ${ARGN})
  set_tests_properties(${name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
endfunction()
cg_test(lower_p1_b1          1 -m ${TDATA}/spd37_lower.mtx -b 1 --check-sym --reorder none)
cg_test(upper_p1_b1          1 -m ${TDATA}/spd37_upper.mtx -b 1 --check-sym)
cg_test(general_p1_b1        1 -m ${TDATA}/spd37_general.mtx -b 1 --check-sym)
cg_test(lower_p3_b4          3 -m ${TDATA}/spd37_lower.mtx -b 4 --reorder none)
cg_test(general_p3_b5_rcm    3 -m ${TDATA}/spd37_general.mtx -b 5 --reorder rcm)
cg_test(upper_p4_b3          4 -m ${TDATA}/spd37_upper.mtx -b 3 --part rows)
cg_test(general_p4_b5_ag     4 -m ${TDATA}/spd37_general.mtx -b 5 --comm allgather)
cg_test(lower_p4_b7_noovl    4 -m ${TDATA}/spd37_lower.mtx -b 7 --overlap 0)
cg_test(lower_p2_b9_generic  2 -m ${TDATA}/spd37_lower.mtx -b 9)
cg_test(lower_p3_b2_full     3 -m ${TDATA}/spd37_lower.mtx -b 2 --ell full)
cg_test(lower_p4_b1_single   4 -m ${TDATA}/spd37_lower.mtx -b 1 --cg single --prec jacobi)
cg_test(p2d_p4_b4_jacobi     4 -m gen:poisson2d:23 -b 4 --prec jacobi)
cg_test(p2d_p3_b3_single     3 -m gen:poisson2d:23 -b 3 --cg single)
cg_test(p3d_p4_b8_full       4 -m gen:poisson3d:9 -b 8 --ell full --overlap 0)
cg_test(p3d_p4_b2_none       4 -m gen:poisson3d:9 -b 2 --reorder none)
cg_test(el3d_p3_b3_generic   3 -m gen:elast3d:6 -b 3 --kernel generic)
cg_test(el3d_p4_b6_rows      4 -m gen:elast3d:5 -b 6 --part rows --comm allgather)
cg_test(el3d_p2_t2_b12       2 -m gen:elast3d:5 -b 12 --ell full -t 2)
if(CG_USE_BLAS AND CBLAS_INCLUDE_DIR AND OPENBLAS_LIBRARY)
  cg_test(el3d_p2_b6_blas    2 -m gen:elast3d:5 -b 6 --kernel blas)
endif()
# arquivo 'symmetric' com as duas metades: deve ser rejeitado
cg_test(reject_both_halves   1 -m ${TDATA}/bad_both_halves.mtx)
set_tests_properties(reject_both_halves PROPERTIES WILL_FAIL TRUE)
# mais processos que linhas de blocos: deve ser rejeitado
cg_test(reject_too_few_blocks 4 -m ${TDATA}/spd37_lower.mtx -b 16)
set_tests_properties(reject_too_few_blocks PROPERTIES WILL_FAIL TRUE)
