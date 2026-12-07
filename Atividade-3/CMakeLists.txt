# -----------------------------------------------------------------------------
# Jacobi 2D: versão sequencial, OpenMP (jacobi_cpu) e CUDA (jacobi_cuda)
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release [-DJACOBI_CUDA=ON]
#   cmake --build build -j 8 && ctest --test-dir build --output-on-failure
# -----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.18)
project(jacobi2d LANGUAGES C)

option(JACOBI_CUDA "Compila a versão CUDA (jacobi_cuda)" ON)
set(JACOBI_ARCH "native" CACHE STRING "Valor de -march para o código de CPU")
set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "Arquiteturas CUDA (80 = A100)")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_FLAGS_RELEASE "-O3")
add_compile_options($<$<COMPILE_LANGUAGE:C>:-march=${JACOBI_ARCH}>
                    $<$<COMPILE_LANGUAGE:C>:-Wall> $<$<COMPILE_LANGUAGE:C>:-Wextra>)

find_package(OpenMP REQUIRED)

# Código comum: opções, malha, sequencial, referência, validação
add_library(jcommon STATIC src/common.c)
target_include_directories(jcommon PUBLIC src)
target_link_libraries(jcommon PUBLIC m)

add_executable(jacobi_cpu src/main_cpu.c src/jacobi_omp.c)
target_link_libraries(jacobi_cpu PRIVATE jcommon OpenMP::OpenMP_C)

if(JACOBI_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
    add_executable(jacobi_cuda src/main_cuda.cu src/jacobi_cuda.cu)
    target_link_libraries(jacobi_cuda PRIVATE jcommon)
    target_compile_options(jacobi_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  else()
    message(WARNING "nvcc não encontrado: jacobi_cuda não será compilado")
  endif()
endif()

# ---- Testes de corretude: N pequenos e "difíceis", iterações ímpares -----------
enable_testing()
set(TREF ${CMAKE_BINARY_DIR}/testref)
function(jtest name exe)
  add_test(NAME ${name} COMMAND $<TARGET_FILE:${exe}> -r 1 -w 0 --ref-dir ${TREF} ${ARGN})
endfunction()
jtest(seq_n67_it13          jacobi_cpu -v seq -n 67 -i 13)
foreach(k naive firsttouch region)
  jtest(omp_${k}_n67_it13   jacobi_cpu -v omp -k ${k} -n 67 -i 13 -t 4)
  jtest(omp_${k}_n130_it20  jacobi_cpu -v omp -k ${k} -n 130 -i 20 -t 3)
endforeach()
if(TARGET jacobi_cuda)
  foreach(k naive shared shared_rt coarse fused2 fused2_rt graph)
    jtest(cuda_${k}_n67_it13  jacobi_cuda -v cuda -k ${k} -n 67 -i 13 --bx 16 --by 4)
    jtest(cuda_${k}_n300_it20 jacobi_cuda -v cuda -k ${k} -n 300 -i 20 --bx 32 --by 8 --cy 7)
  endforeach()
  jtest(cuda_fused2_n33_it1   jacobi_cuda -v cuda -k fused2 -n 33 -i 1 --bx 8 --by 8)
  jtest(cuda_fused2_n129_b64x2 jacobi_cuda -v cuda -k fused2 -n 129 -i 31 --bx 64 --by 2)
endif()
