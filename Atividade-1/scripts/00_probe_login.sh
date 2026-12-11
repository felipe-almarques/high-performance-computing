#!/bin/bash
# -----------------------------------------------------------------------------
# Coleta informações do ambiente no nó de login (lovelace).
# Apenas comandos leves de leitura: nada é compilado ou executado em paralelo.
#   bash scripts/00_probe_login.sh | tee results/probe_login.txt
# -----------------------------------------------------------------------------
set -u
sec() { printf '\n===== %s =====\n' "$*"; }

sec "host / SO"
hostname; uname -r; cat /etc/os-release | grep -E '^(NAME|VERSION)='
sec "CPU"
lscpu | grep -E 'Model name|^CPU\(s\)|Socket|NUMA node\(s\)'
sec "OFED / rdma-core"
command -v ofed_info >/dev/null && ofed_info -s || echo "ofed_info: não encontrado"
rpm -q rdma-core libibverbs ucx mlnx-ofa_kernel 2>/dev/null
sec "Dispositivos InfiniBand"
command -v ibv_devinfo >/dev/null && ibv_devinfo | grep -E 'hca_id|fw_ver|board_id|link_layer|state|active_width|active_speed' \
  || ls /sys/class/infiniband 2>/dev/null
for p in /sys/class/infiniband/*/ports/*; do
  [ -r "$p/rate" ] && echo "$p: $(cat "$p/rate") $(cat "$p/state")"
done
sec "Compiladores"
gcc --version | head -1; command -v gfortran && gfortran --version | head -1
sec "Módulos relevantes"
module -t avail 2>&1 | grep -iE 'apptainer|singularity|spack|gnu|gcc|ucx|mpich' | head -40
sec "Apptainer"
module load apptainer/1.5.0 2>/dev/null && apptainer --version
grep -c "^$USER:" /etc/subuid 2>/dev/null | sed 's/^/entradas em \/etc\/subuid: /'
sec "Acesso à internet (login)"
curl -sI --max-time 10 https://github.com | head -1 || echo "sem acesso"
sec "Filas PBS"
qstat -Q 2>/dev/null
for q in parexp paralela par16 testes; do
  echo "--- $q"; qstat -Qf "$q" 2>/dev/null | grep -iE 'resources_(max|min|default)|default_chunk|max_run|enabled|started'
done
sec "Nós (estado/recursos, resumo)"
pbsnodes -aSj 2>/dev/null | head -60
sec "Áreas de disco"
echo "HOME=$HOME"; df -h "$HOME" /work 2>/dev/null
