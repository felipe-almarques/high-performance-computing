# 
# OSU Micro-Benchmarks com MPICH (CH4 + UCX) para InfiniBand - Atividade 1
# 
# Conteúdo:
#   Ubuntu 24.04
#   GNU compilers (GCC do Ubuntu 24.04)
#   rdma-core 48.0 (bibliotecas de usuário InfiniBand/verbs, mesma versão do cluster)
#   UCX (mesma versão do host)
#   MPICH (mesma versão do host, --with-device=ch4:ucx)
#   OSU Micro-Benchmarks (mesma versão do host)
# 
# Gerar os arquivos de especificação:
#   hpccm --recipe osu_mpich_ucx.py --format singularity --singularity-version=3.2 > osu_mpich_ucx.def
#   hpccm --recipe osu_mpich_ucx.py --format docker > Dockerfile
# 
# Os parâmetros podem ser alterados com --userarg, por exemplo:
#   hpccm --recipe osu_mpich_ucx.py --userarg rdma_core=48.0 mpich=5.0.2
# 
# Sobre o "Mellanox OFED": os nós do Lovelace NÃO usam o pacote MLNX_OFED
# (`ofed_info` inexistente, `mlnx-ofa_kernel` não instalado). A pilha InfiniBand
# do host é a nativa do AlmaLinux 8.10: driver mlx5_core do kernel 4.18.0-553 e
# as bibliotecas de espaço de usuário do rdma-core 48.0 (que é a base upstream
# do OFED e contém o provider mlx5). Para manter a mesma versão e a
# compatibilidade com o driver do host, o contêiner compila o rdma-core 48.0.
# Se o cluster usasse MLNX_OFED, bastaria trocar o bloco por
# `mlnx_ofed(version='<ofed_info -s>', oslabel='ubuntu24.04')`.
# 

FROM ubuntu:24.04 AS build

# GNU compiler
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        g++ \
        gcc && \
    rm -rf /var/lib/apt/lists/*

# RDMA Core version 48.0
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        cmake \
        libnl-3-dev \
        libnl-route-3-dev \
        libudev-dev \
        make \
        pkg-config \
        python3 \
        wget && \
    rm -rf /var/lib/apt/lists/*
RUN mkdir -p /var/tmp && wget -q -nc -P /var/tmp https://github.com/linux-rdma/rdma-core/archive/v48.0.tar.gz && \
    mkdir -p /var/tmp && tar -x -f /var/tmp/v48.0.tar.gz -C /var/tmp -z && \
    mkdir -p /var/tmp/rdma-core-48.0/build && cd /var/tmp/rdma-core-48.0/build && CC=gcc CFLAGS='-O2 -march=znver1 -mtune=znver1' CXX=g++ CXXFLAGS='-O2 -march=znver1 -mtune=znver1' cmake -DCMAKE_INSTALL_PREFIX=/usr/local/rdma-core -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DNO_MAN_PAGES=1 -DNO_PYVERBS=1 /var/tmp/rdma-core-48.0 && \
    cmake --build /var/tmp/rdma-core-48.0/build --target all -- -j4 && \
    cmake --build /var/tmp/rdma-core-48.0/build --target install -- -j4 && \
    rm -rf /var/tmp/rdma-core-48.0 /var/tmp/v48.0.tar.gz
ENV CPATH=/usr/local/rdma-core/include:$CPATH \
    LD_LIBRARY_PATH=/usr/local/rdma-core/lib:/usr/local/rdma-core/lib64:$LD_LIBRARY_PATH \
    LIBRARY_PATH=/usr/local/rdma-core/lib:/usr/local/rdma-core/lib64:$LIBRARY_PATH \
    PATH=/usr/local/rdma-core/bin:$PATH

# UCX version 1.23.0
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        binutils-dev \
        file \
        libnuma-dev \
        make \
        wget && \
    rm -rf /var/lib/apt/lists/*
RUN mkdir -p /var/tmp && wget -q -nc -P /var/tmp https://github.com/openucx/ucx/releases/download/v1.23.0/ucx-1.23.0.tar.gz && \
    mkdir -p /var/tmp && tar -x -f /var/tmp/ucx-1.23.0.tar.gz -C /var/tmp -z && \
    cd /var/tmp/ucx-1.23.0 &&  CC=gcc CFLAGS='-O2 -march=znver1 -mtune=znver1' CXX=g++ CXXFLAGS='-O2 -march=znver1 -mtune=znver1' ./configure --prefix=/usr/local/ucx --disable-assertions --disable-debug --disable-doxygen-doc --disable-logging --disable-params-check --enable-cma --enable-optimizations --with-dc --with-dm --with-ib-hw-tm --with-mlx5-dv --with-rc --with-rdmacm=/usr/local/rdma-core --with-ud --with-verbs=/usr/local/rdma-core --without-cuda --without-gdrcopy --without-knem --without-xpmem && \
    make -j4 && \
    make -j4 install && \
    rm -rf /var/tmp/ucx-1.23.0 /var/tmp/ucx-1.23.0.tar.gz
ENV CPATH=/usr/local/ucx/include:$CPATH \
    LD_LIBRARY_PATH=/usr/local/ucx/lib:$LD_LIBRARY_PATH \
    LIBRARY_PATH=/usr/local/ucx/lib:$LIBRARY_PATH \
    PATH=/usr/local/ucx/bin:$PATH

# MPICH version 5.0.2
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        file \
        gzip \
        make \
        openssh-client \
        perl \
        python3 \
        tar \
        wget && \
    rm -rf /var/lib/apt/lists/*
RUN mkdir -p /var/tmp && wget -q -nc -P /var/tmp https://www.mpich.org/static/downloads/5.0.2/mpich-5.0.2.tar.gz && \
    mkdir -p /var/tmp && tar -x -f /var/tmp/mpich-5.0.2.tar.gz -C /var/tmp -z && \
    cd /var/tmp/mpich-5.0.2 &&  CC=gcc CFLAGS='-O2 -march=znver1 -mtune=znver1' CXX=g++ CXXFLAGS='-O2 -march=znver1 -mtune=znver1' ./configure --prefix=/usr/local/mpich --disable-fortran --enable-fast=O2 --enable-romio --with-device=ch4:ucx --with-pm=hydra --with-ucx=/usr/local/ucx && \
    make -j4 && \
    make -j4 install && \
    rm -rf /var/tmp/mpich-5.0.2 /var/tmp/mpich-5.0.2.tar.gz
ENV LD_LIBRARY_PATH=/usr/local/mpich/lib:$LD_LIBRARY_PATH \
    PATH=/usr/local/mpich/bin:$PATH

# https://mvapich.cse.ohio-state.edu/download/mvapich/osu-micro-benchmarks-7.5.3.tar.gz
RUN mkdir -p /var/tmp && wget -q -nc -P /var/tmp https://mvapich.cse.ohio-state.edu/download/mvapich/osu-micro-benchmarks-7.5.3.tar.gz && \
    mkdir -p /var/tmp && tar -x -f /var/tmp/osu-micro-benchmarks-7.5.3.tar.gz -C /var/tmp -z && \
    cd /var/tmp/osu-micro-benchmarks-7.5.3 &&  CC=mpicc CFLAGS='-O2 -march=znver1 -mtune=znver1' CXX=mpicxx CXXFLAGS='-O2 -march=znver1 -mtune=znver1' LDFLAGS=-lrt ./configure --prefix=/usr/local/osu && \
    make -j4 && \
    make -j4 install && \
    rm -rf /var/tmp/osu-micro-benchmarks-7.5.3 /var/tmp/osu-micro-benchmarks-7.5.3.tar.gz

FROM ubuntu:24.04

# GNU compiler runtime
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# RDMA Core
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libnl-3-200 \
        libnl-route-3-200 \
        libnuma1 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/rdma-core /usr/local/rdma-core
ENV CPATH=/usr/local/rdma-core/include:$CPATH \
    LD_LIBRARY_PATH=/usr/local/rdma-core/lib:/usr/local/rdma-core/lib64:$LD_LIBRARY_PATH \
    LIBRARY_PATH=/usr/local/rdma-core/lib:/usr/local/rdma-core/lib64:$LIBRARY_PATH \
    PATH=/usr/local/rdma-core/bin:$PATH

# UCX
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libbinutils && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/ucx /usr/local/ucx
ENV CPATH=/usr/local/ucx/include:$CPATH \
    LD_LIBRARY_PATH=/usr/local/ucx/lib:$LD_LIBRARY_PATH \
    LIBRARY_PATH=/usr/local/ucx/lib:$LIBRARY_PATH \
    PATH=/usr/local/ucx/bin:$PATH

# MPICH
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssh-client && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/mpich /usr/local/mpich
ENV LD_LIBRARY_PATH=/usr/local/mpich/lib:$LD_LIBRARY_PATH \
    PATH=/usr/local/mpich/bin:$PATH

# https://mvapich.cse.ohio-state.edu/download/mvapich/osu-micro-benchmarks-7.5.3.tar.gz
COPY --from=build /usr/local/osu /usr/local/osu

RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libnuma1 && \
    rm -rf /var/lib/apt/lists/*

ENV PATH=/usr/local/osu/libexec/osu-micro-benchmarks/mpi/pt2pt:/usr/local/osu/libexec/osu-micro-benchmarks/mpi/collective:$PATH

LABEL mpich.version=5.0.2 \
    org.hpccm.recipe=osu_mpich_ucx.py \
    osu.version=7.5.3 \
    rdma-core.version=48.0 \
    ucx.version=1.23.0
