#!/usr/bin/env bash
set -uo pipefail
ROOT=${D4_ROOT:-.}
BOLTZ=${D4_BOLTZ:-boltz}
PDBBIND=${D4_PDBBIND:-$ROOT/pdbbind_core/v2013-core}
INPUTS=${D4_PDBBIND_INPUTS:-$ROOT/pdbbind_core/inputs}
OUT=${D4_OUT:-$ROOT/runs/pdbbind_core/out}
SEED=${D4_SEED:-42}
NW=${D4_WORKERS:-4}
cd "$ROOT" || exit 1
mkdir -p "$OUT" "$ROOT/logs/pdbbind_core"
mapfile -t IDS < <(ls "$INPUTS"/*.yaml 2>/dev/null | xargs -n1 basename | sed 's/.yaml$//')
echo "cases: ${#IDS[@]} start $(date -Is)"
done_one() { compgen -G "$OUT/boltz_results_$1/predictions/$1/$1_model_0.pdb" > /dev/null; }
run_one() {
  local gpu="$1" id="$2"
  if done_one "$id"; then return 0; fi
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="$gpu" "$BOLTZ" predict "$INPUTS/$id.yaml"     --out_dir "$OUT" --cache "$ROOT/runs/cache" --seed "$SEED"     --diffusion_samples 1 --output_format pdb --num_workers 1     --accelerator gpu --devices 1 --no_kernels     > "$ROOT/logs/pdbbind_core/${id}.log" 2>&1 < /dev/null
  echo "DONE $id rc=$? secs=$(( $(date +%s) - t0 ))"
}
worker() {
  local idx="$1" n=0 gpu
  gpu=$((idx % NW))
  for id in "${IDS[@]}"; do
    if [ $((n % NW)) -eq "$idx" ]; then run_one "$gpu" "$id"; fi
    n=$((n + 1))
  done
}
for i in $(seq 0 $((NW - 1))); do worker "$i" & done
wait
touch "$ROOT/logs/pdbbind_core/all.done"
echo "ALL DONE $(date -Is)"
