#!/bin/bash
# -----------------------------------------------------------------------------
# Launcher remoto do Hydra (MPICH) sobre o PBS TM.
#
# O Hydra monta o comando do proxy remoto pensando em um shell do outro lado
# (como no ssh), por exemplo com o caminho entre aspas:
#   "/.../bin/hydra_pmi_proxy" --control-port ...
# O pbs_tmrsh executa o programa diretamente, sem shell, e procuraria um arquivo
# cujo nome contém as aspas ("No such file or directory"). Aqui o comando é
# repassado por `bash -c`, que interpreta as aspas como um shell remoto faria.
#
#   uso (pelo Hydra): pbs_tmrsh_shell.sh [-l usuário] [-n] <host> <comando...>
# -----------------------------------------------------------------------------
opts=()
while [[ ${1:-} == -* ]]; do
  case $1 in
    -l) opts+=("$1" "$2"); shift 2 ;;
    *)  opts+=("$1"); shift ;;
  esac
done
host=$1; shift
exec /opt/pbs/bin/pbs_tmrsh "${opts[@]}" "$host" /bin/bash -c "$*"
