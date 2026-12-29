#!/bin/bash
# The sequence reader's pilot on this PC's GPU, end to end: render ~100k systems,
# train the 23M "pilot" model, read the real benchmarks with it, fuse it with the
# detector on olimpic_dev. Every step resumes where it stopped when rerun.
#
#   PRIMAVISTA_DATA=... PY=<python with CUDA torch> bash train/seq_pilot.sh [systems=100000] [steps=20000]
#
# Env: GATE   optional command of a shared job queue that runs `--name NAME
#             --max-gb GB -- CMD...` (rendering, reading and fusion go through it;
#             the GPU training does not)
#      BATCH=16 ACCUM=4 (64 systems per step; halve BATCH and double ACCUM if the
#             timing run runs out of GPU memory)
# It refuses to start while another program computes on the GPU.
set -eu
SYSTEMS=${1:-100000}
STEPS=${2:-20000}
BATCH=${BATCH:-16}
ACCUM=${ACCUM:-4}
PY=${PY:-python}
D=${PRIMAVISTA_DATA:?set PRIMAVISTA_DATA}
SEQ=$D/seq
R=$SEQ/results
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO

gated() {   # gated NAME GB CMD...: through the job queue when there is one
  local name=$1 gb=$2; shift 2
  if [ -n "${GATE:-}" ]; then $GATE --name "seq:$name" --max-gb "$gb" -- "$@"; else "$@"; fi
}

if command -v nvidia-smi >/dev/null && [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "the GPU is in use by another program: not starting" >&2
  exit 1
fi

# 1. data: validation first, then the training shards in the background (the
#    training re-lists the folders and takes new shards as they appear)
gated val 3 $PY train/seq_data.py shards --split val --systems 2000 --workers 3 --seed 1
gated val-ms 3 $PY train/seq_data.py shards --source mscore --split val --systems 1000 --workers 3 --seed 1
( gated train-ms 3 $PY train/seq_data.py shards --source mscore --split train --systems $((SYSTEMS / 2)) --workers 3 --seed 0
  gated train 3 $PY train/seq_data.py shards --split train --systems "$SYSTEMS" --workers 3 --seed 0
) > "$SEQ/pilot_render.log" 2>&1 &

until [ "$(ls "$SEQ"/shards/train/*.tar "$SEQ"/shards/train_ms/*.tar 2>/dev/null | wc -l)" -ge 8 ]; do sleep 60; done
TRAIN=$SEQ/shards/train,$SEQ/shards/train_ms
COMMON="--config pilot --train $TRAIN --val $SEQ/shards/val --batch $BATCH --accum $ACCUM --workers 3 --max-gb 6"
# 2. 200 timed steps: systems_s in runs/pilot_timing/log.jsonl gives the hours
$PY train/seq_train.py --run "$SEQ/runs/pilot_timing" $COMMON --steps 200 --warmup 50 \
  --eval-every 1000000 --save-every 1000000 --val-n 16
# 3. the pilot (EMA weights kept every 5k steps, to choose on real scans)
$PY train/seq_train.py --run "$SEQ/runs/pilot" $COMMON --steps "$STEPS" --lr 5e-4 --warmup 1500 \
  --eval-every 2500 --save-every 500 --val-n 400 --keep-every 5000
M=$SEQ/runs/pilot/best.safetensors

# 4. real images: the sequence reader alone (N-best kept), the detector on the same
#    olimpic_dev systems, then the fusion and its bar oracle
gated read-pilot 6 $PY train/real_bench.py --engine seq --model "$M" --beam 4 \
  --sets olimpic_dev,grandstaff,camera_grandstaff --limit 500 --run seq-pilot --results "$R" --workers 2 --threads 3
gated det-dev 6 $PY train/real_bench.py --sets olimpic_dev --limit 500 --run det-dev --results "$R" --workers 2 --threads 3
gated fuse-pilot 4 $PY train/seq_fuse.py --set olimpic_dev --det "$R/det-dev" --seq "$R/seq-pilot" \
  --model "$M" --out "$R/fused-pilot"
echo "done: $R/seq-pilot, $R/det-dev, $R/fused-pilot"
