#!/bin/bash
# -----------------------------------------------------------------------------
# Compila (CMake + ctest) e executa um plano de experimentos. Chamado pelos
# scripts PBS (pbs/cpu.pbs e pbs/gpu.pbs), mas também funciona interativamente:
#     source env.sh && bash scripts/run_plan.sh cpu plans/cpu.txt
#
# Cada linha do plano:   tag  executável(cpu|cuda)  bind  argumentos...
#   bind: close | spread | -   (OMP_PROC_BIND; com close/spread, OMP_PLACES=cores)
# Saída: results/<plano>_<jobid>/ com raw.log, results.csv, verify.csv,
#        environment.txt, build.log, ctest.log e uma cópia do plano.
# -----------------------------------------------------------------------------
set -u
KIND=${1:?uso: run_plan.sh cpu|gpu plano.txt}
PLAN=${2:?uso: run_plan.sh cpu|gpu plano.txt}
: "${ATIV3_DIR:?faça source env.sh antes}"
JOBID="${PBS_JOBID:-local$$}"
JOBID="${JOBID%%.*}"
OUT="$ATIV3_DIR/results/$(basename "$PLAN" .txt)_$JOBID"
BUILD="$ATIV3_DIR/build-$KIND"
mkdir -p "$OUT"
cp "$PLAN" "$OUT/plan.txt"

{
  echo "job=${PBS_JOBID:-local} queue=${PBS_QUEUE:-local} host=$(hostname) plan=$PLAN"
  echo "date=$(date -Is)"
  cat /etc/redhat-release 2>/dev/null; uname -r
  gcc --version | head -1; cmake --version | head -1
  command -v nvcc > /dev/null && nvcc --version | tail -2
  lscpu | grep -E "Model name|^CPU\(s\)|Socket|Core\(s\)|NUMA node|L2|L3|MHz"
  free -g | head -2
  echo "affinity: $(taskset -pc $$ 2>/dev/null)"
  command -v nvidia-smi > /dev/null && nvidia-smi -L && \
    nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,mig.mode.current --format=csv
} > "$OUT/environment.txt" 2>&1

CUDA_FLAG=OFF; [[ $KIND == gpu ]] && CUDA_FLAG=ON
{ cmake -S "$ATIV3_DIR" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DJACOBI_CUDA=$CUDA_FLAG &&
  cmake --build "$BUILD" -j 8; } > "$OUT/build.log" 2>&1 || { echo "falha na compilação"; exit 1; }
ctest --test-dir "$BUILD" --output-on-failure > "$OUT/ctest.log" 2>&1
echo "ctest: $(grep -E 'tests passed|tests failed' "$OUT/ctest.log")"

nfail=0
while read -r tag exe bind args; do
  [[ -z "$tag" || "$tag" == \#* ]] && continue
  args="${args%$'\r'}"
  if [[ "$bind" == "-" ]]; then unset OMP_PROC_BIND OMP_PLACES
  else export OMP_PROC_BIND="$bind" OMP_PLACES=cores; fi
  echo "### $(date +%T) $tag $exe bind=$bind $args" >> "$OUT/raw.log"
  # shellcheck disable=SC2086
  "$BUILD/jacobi_$exe" --tag "$tag" $args >> "$OUT/raw.log" 2>&1 < /dev/null
  rc=$?
  (( rc != 0 )) && { nfail=$((nfail + 1)); echo "### ERRO rc=$rc" >> "$OUT/raw.log"; }
  last=$(grep -E '^(RESULT|VERIFY)' "$OUT/raw.log" | tail -1 | cut -d, -f1,15-16)
  echo "$(date +%T) $tag $exe bind=$bind $args rc=$rc $last"
done < "$PLAN"

grep -h '^HEADER' "$OUT/raw.log" | head -1 | cut -d, -f2- > "$OUT/results.csv"
grep -h '^RESULT' "$OUT/raw.log" | cut -d, -f2- >> "$OUT/results.csv"
echo "tag,version,variant,n,iters,threads,bind,bx,by,cy,max_abs,max_rel,nfail,status,verify_s,ref_s,ref_source" > "$OUT/verify.csv"
grep -h '^VERIFY' "$OUT/raw.log" | cut -d, -f2- >> "$OUT/verify.csv"
echo "Resultados em $OUT ($nfail falhas)"
exit $(( nfail > 0 ))
