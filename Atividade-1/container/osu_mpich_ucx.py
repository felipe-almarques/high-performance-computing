"""
OSU Micro-Benchmarks com MPICH (CH4 + UCX) para InfiniBand - Atividade 1

Conteúdo:
  Ubuntu 24.04
  GNU compilers (GCC do Ubuntu 24.04)
  rdma-core 48.0 (bibliotecas de usuário InfiniBand/verbs, mesma versão do cluster)
  UCX (mesma versão do host)
  MPICH (mesma versão do host, --with-device=ch4:ucx)
  OSU Micro-Benchmarks (mesma versão do host)

Gerar os arquivos de especificação:
  hpccm --recipe osu_mpich_ucx.py --format singularity --singularity-version=3.2 > osu_mpich_ucx.def
  hpccm --recipe osu_mpich_ucx.py --format docker > Dockerfile

Os parâmetros podem ser alterados com --userarg, por exemplo:
  hpccm --recipe osu_mpich_ucx.py --userarg rdma_core=48.0 mpich=5.0.2

Sobre o "Mellanox OFED": os nós do Lovelace NÃO usam o pacote MLNX_OFED
(`ofed_info` inexistente, `mlnx-ofa_kernel` não instalado). A pilha InfiniBand
do host é a nativa do AlmaLinux 8.10: driver mlx5_core do kernel 4.18.0-553 e
as bibliotecas de espaço de usuário do rdma-core 48.0 (que é a base upstream
do OFED e contém o provider mlx5). Para manter a mesma versão e a
compatibilidade com o driver do host, o contêiner compila o rdma-core 48.0.
Se o cluster usasse MLNX_OFED, bastaria trocar o bloco por
`mlnx_ofed(version='<ofed_info -s>', oslabel='ubuntu24.04')`.
"""
# pylint: disable=undefined-variable  (Stage0/Stage1/USERARG são injetados pelo hpccm)
from packaging.version import Version

import hpccm  # noqa: F401

# ----------------------------------------------------------------------------
# Parâmetros (padrões = versões usadas no host via Spack, ver ../env.sh)
# ----------------------------------------------------------------------------
rdma_core_version = USERARG.get('rdma_core', '48.0')    # `rpm -q rdma-core` no cluster
mpich_version = USERARG.get('mpich', '5.0.2')
ucx_version = USERARG.get('ucx', '1.23.0')
osu_version = USERARG.get('osu', '7.5.3')
march = USERARG.get('march', 'znver1')                   # = target=zen do Spack (GCC 8.5 do host não tem znver2)
jobs = USERARG.get('jobs', '4')                          # build no nó de login: -j baixo

if Version(mpich_version) < Version('4.0'):
    raise RuntimeError('a receita assume MPICH >= 4 (CH4 + UCX)')

# Mesmas flags de otimização que o Spack usa para o alvo zen no host
toolchain = hpccm.toolchain(
    CC='gcc', CXX='g++',
    CFLAGS='-O2 -march={0} -mtune={0}'.format(march),
    CXXFLAGS='-O2 -march={0} -mtune={0}'.format(march))

# ============================================================================
# Stage 0: build
# ============================================================================
Stage0 += comment(__doc__, reformat=False)
Stage0 += baseimage(image='ubuntu:24.04', _distro='ubuntu24', _as='build')

# Compiladores GNU (sem Fortran: os benchmarks são C/C++ e o host usa ~fortran)
Stage0 += gnu(fortran=False)

# Bibliotecas de espaço de usuário InfiniBand (libibverbs, provider mlx5,
# librdmacm, libibumad) na mesma versão do host: rdma-core 48.0
Stage0 += rdma_core(
    version=rdma_core_version, prefix='/usr/local/rdma-core',
    toolchain=toolchain, parallel=jobs,
    ospackages=['cmake', 'libudev-dev', 'libnl-3-dev', 'libnl-route-3-dev',
                'make', 'pkg-config', 'python3', 'wget', 'ca-certificates'],
    cmake_opts=['-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_INSTALL_LIBDIR=lib',
                '-DNO_MAN_PAGES=1', '-DNO_PYVERBS=1'])

# UCX com transportes InfiniBand (equivalente às variantes do spack.yaml)
Stage0 += ucx(
    version=ucx_version, prefix='/usr/local/ucx',
    ofed='/usr/local/rdma-core', cuda=False, gdrcopy=False, knem=False, xpmem=False,
    toolchain=toolchain, parallel=jobs,
    configure_opts=['--enable-optimizations', '--disable-logging',
                    '--disable-debug', '--disable-assertions',
                    '--disable-params-check', '--disable-doxygen-doc',
                    '--with-rc', '--with-ud', '--with-dc', '--with-mlx5-dv',
                    '--with-ib-hw-tm', '--with-dm', '--enable-cma'])

# MPICH CH4 + UCX, mesmo process manager (hydra) e PMI padrão do host
Stage0 += mpich(
    version=mpich_version, prefix='/usr/local/mpich',
    toolchain=toolchain, parallel=jobs,
    ospackages=['file', 'gzip', 'make', 'openssh-client', 'perl', 'python3',
                'tar', 'wget', 'ca-certificates'],
    configure_opts=['--with-device=ch4:ucx', '--with-ucx=/usr/local/ucx',
                    '--with-pm=hydra', '--disable-fortran',
                    '--enable-romio', '--enable-fast=O2'])

# OSU Micro-Benchmarks compilados com o MPICH do contêiner
Stage0 += generic_autotools(
    url='https://mvapich.cse.ohio-state.edu/download/mvapich/'
        'osu-micro-benchmarks-{}.tar.gz'.format(osu_version),
    prefix='/usr/local/osu',
    toolchain=hpccm.toolchain(CC='mpicc', CXX='mpicxx',
                              CFLAGS=toolchain.CFLAGS,
                              CXXFLAGS=toolchain.CXXFLAGS,
                              LDFLAGS='-lrt'),
    parallel=jobs)

# ============================================================================
# Stage 1: runtime (apenas bibliotecas e binários necessários para executar)
# ============================================================================
Stage1 += baseimage(image='ubuntu:24.04', _distro='ubuntu24')
Stage1 += Stage0.runtime()
# UCX é ligado a libnuma (libnuma-dev no estágio de build)
Stage1 += packages(ospackages=['libnuma1'])
Stage1 += environment(variables={
    'PATH': '/usr/local/osu/libexec/osu-micro-benchmarks/mpi/pt2pt:'
            '/usr/local/osu/libexec/osu-micro-benchmarks/mpi/collective:$PATH'})
Stage1 += label(metadata={
    'org.hpccm.recipe': 'osu_mpich_ucx.py',
    'mpich.version': mpich_version,
    'ucx.version': ucx_version,
    'osu.version': osu_version,
    'rdma-core.version': rdma_core_version})
