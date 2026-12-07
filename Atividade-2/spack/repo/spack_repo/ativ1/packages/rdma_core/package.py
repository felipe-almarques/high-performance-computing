# Overlay da Atividade 1: herda o pacote rdma-core do repositório builtin do
# Spack e acrescenta apenas a versão 48.0, a mesma instalada no AlmaLinux 8.10
# dos nós do Lovelace (rpm -q rdma-core -> rdma-core-48.0-1.el8). O cluster não
# tem os cabeçalhos (rdma-core-devel), por isso a biblioteca é compilada no
# espaço do usuário, na mesma versão usada no contêiner.
from spack_repo.builtin.packages.rdma_core.package import RdmaCore as BuiltinRdmaCore

from spack.package import *


class RdmaCore(BuiltinRdmaCore):
    """RDMA core userspace libraries (com a versão 48.0 do host)."""

    version("48.0", sha256="78282756a281f12f0c2baedd207d6a16ad6b3ca68b87acddbf085e2f780b4840")
