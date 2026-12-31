#!/bin/bash
# The sequence reader's main run on one rented GPU (Linux with a CUDA PyTorch
# image). This script creates no account and spends nothing: the owner starts
# the machine; see docs/seq-reader.md section 6 for GPU choice, hours and cost.
#
#   1. here:  python train/seq_data.py pack
#             -> $PRIMAVISTA_DATA/seq/upload/seq_sources.tar (scores, PDFs, fonts)
#   2. copy the repo (git bundle / clone) and that tar to the machine
#   3. there: bash train/seq_cloud.sh seq_sources.tar [config=main] [steps=120000]
#             (NGPU=4 ... on a machine with 4 GPUs: data-parallel, --batch per GPU,
#             so divide the steps by NGPU for the same number of systems seen)
#   4. back:  copy pv_data/seq/runs/<config>/{best.safetensors,ema_*.safetensors,log.jsonl,args.json}
#             and score them here on olimpic_dev (real_bench.py --engine seq --model ...):
#             the checkpoint is chosen on real scans, the synthetic val only guides the run
#
# Rendering runs on the machine's CPUs while the GPU trains: the training
# re-lists the shard folders and picks up new shards as they are written.
set -eu
TAR=${1:?usage: seq_cloud.sh seq_sources.tar [config] [steps]}
CONFIG=${2:-main}
STEPS=${3:-120000}
BATCH=${BATCH:-64}
NGPU=${NGPU:-1}
SYSTEMS=${SYSTEMS:-1000000}
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PRIMAVISTA_DATA=${PRIMAVISTA_DATA:-$HOME/pv_data}
SEQ=$PRIMAVISTA_DATA/seq
mkdir -p "$PRIMAVISTA_DATA"
tar -xf "$TAR" -C "$PRIMAVISTA_DATA"

# free text fonts for the words Verovio draws (titles, tempo, lyrics)
if command -v apt-get >/dev/null; then
  apt-get update -qq && apt-get install -y -qq fonts-liberation fonts-texgyre fonts-dejavu-core || true
fi
pip install -q -e "$REPO" verovio resvg_py lxml pypdfium2 fonttools safetensors
cd "$REPO"

N=$(nproc)
RW=$(( N > 6 * NGPU + 6 ? N - 6 * NGPU : 4 ))   # render workers; 6 cores per GPU stay with its data loader
python train/seq_data.py weights --workers $RW          # tuplet-rich scores drawn more often
python train/seq_data.py shards --split val --systems 3000 --workers $RW --seed 1
python train/seq_data.py shards --source mscore --split val --systems 100000 --workers $RW --seed 1
python train/seq_data.py shards --source mscore --split train --systems 100000 --workers $RW --seed 0
nohup python train/seq_data.py shards --split train --systems $SYSTEMS --workers $RW --seed 0 \
  > "$SEQ/render.log" 2>&1 &
until [ "$(ls "$SEQ"/shards/train/*.tar 2>/dev/null | wc -l)" -ge 20 ]; do sleep 60; done

TRAIN=$SEQ/shards/train,$SEQ/shards/train_ms
RUN="python"
[ "$NGPU" -gt 1 ] && RUN="torchrun --standalone --nproc_per_node $NGPU"
# 300 timed steps first: systems_s in runs/timing/log.jsonl decides the hours
$RUN train/seq_train.py --run "$SEQ/runs/timing" --config "$CONFIG" --train "$TRAIN" \
  --val "$SEQ/shards/val" --steps 300 --batch "$BATCH" --warmup 100 --workers 6 \
  --eval-every 1000000 --save-every 1000000 --val-n 16
# training scores holding >= 25 % of a benchmark system's rare fingerprints are left out
# (train/seq_contam.py; renderings skip them too)
$RUN train/seq_train.py --run "$SEQ/runs/$CONFIG" --config "$CONFIG" --train "$TRAIN" \
  --exclude-extra "$SEQ/contam/exclude_systems.jsonl" \
  --val "$SEQ/shards/val" --steps "$STEPS" --batch "$BATCH" --lr 5e-4 --warmup 3000 \
  --workers 6 --eval-every 5000 --save-every 1000 --val-n 400 --keep-every 10000
