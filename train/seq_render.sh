#!/usr/bin/env bash
# Render the sequence reader's training shards in short chunks through a shared
# job queue until each folder holds its target (seq_data.py shards is resumable;
# a chunk stops cleanly after MINUTES). Runs in the background; safe to stop and
# rerun at any time.
#
#   PRIMAVISTA_DATA=... PY=<python> [GATE=<gate.py>] [CODE=<frozen repo copy>] \
#     bash train/seq_render.sh SPLIT:SOURCE:SYSTEMS [SPLIT:SOURCE:SYSTEMS ...]
#   e.g. bash train/seq_render.sh train2:mscore:20000 train:verovio:83000   (-> shards/train2_ms, shards/train)
#
# env: WORKERS (2), MINUTES (27), PRIORITY (5), MAXGB (3), DEADLINE (epoch
# seconds: no chunk starts after it). Without GATE the
# chunks run directly. A folder is done when it holds SYSTEMS samples or when a
# chunk adds nothing (its score list is used up).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
CODE="${CODE:-$HERE}"
PY="${PY:-python}"
WORKERS="${WORKERS:-2}"; MINUTES="${MINUTES:-27}"; PRIORITY="${PRIORITY:-5}"; MAXGB="${MAXGB:-3}"
SEQ="$PRIMAVISTA_DATA/seq"
written() {   # samples in a folder's finished shards
    "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['written'])" "$1/progress.json" 2>/dev/null || echo 0
}
for job in "$@"; do
    IFS=: read -r split source systems <<< "$job"
    suffix=""; [ "$source" = mscore ] && suffix="_ms"
    folder="$SEQ/shards/$split$suffix"
    while :; do
        if [ -n "${DEADLINE:-}" ] && [ "$(date +%s)" -ge "$DEADLINE" ]; then
            echo "$(date +%T) deadline reached; stopping before the next chunk"; exit 0
        fi
        before=$(written "$folder")
        if [ "$before" -ge "$systems" ]; then echo "$(date +%T) $split$suffix: $before >= $systems, done"; break; fi
        cmd=("$PY" "$CODE/train/seq_data.py" shards --split "$split" --source "$source" --systems "$systems"
             --workers "$WORKERS" --max-minutes "$MINUTES")
        echo "$(date +%T) $split$suffix: $before systems; next chunk"
        if [ -n "${GATE:-}" ]; then
            "$PY" "$GATE" --name "seq:render-$split" --priority "$PRIORITY" --max-gb "$MAXGB" -- "${cmd[@]}"
        else
            "${cmd[@]}"
        fi
        rc=$?
        after=$(written "$folder")
        echo "$(date +%T) $split$suffix: chunk exit $rc, $before -> $after systems"
        if [ "$after" -le "$before" ]; then
            if [ "$rc" -ne 0 ]; then echo "chunk failed; retry in 5 min"; sleep 300; continue; fi
            echo "$(date +%T) $split$suffix: no new systems (scores used up), done"; break
        fi
    done
done
