#!/bin/bash
# Prepare a collected cloud set (windows_cloud.json, outputs/backlight/collect_cloud1/BRIEF.md): cut the windows into
# clips and run the tracker on them, one clip at a time. Can be run again while the collection grows: finished clips
# are kept. Prints counts only (safe for the blind set).
# usage: tools/cloud_prep.sh data/cloud_web1 outputs/backlight/cloud/tracklogs_web1
set -e
cd /home/zephyr/2026/recog
P=/home/zephyr/miniconda3/envs/recog/bin; SET=$1; LOGS=$2
mkdir -p "$LOGS"
$P/python tools/merge_windows.py "$SET" --blind
$P/python tools/cut_windows.py "$SET" "${SET}_clips" > "$LOGS/cut.log" 2>&1
for f in "${SET}_clips"/*/clip_w*.mp4; do
  n=$(basename "$(dirname "$f")"); s=$(basename "$f" .mp4)
  [ -f "$LOGS/${n}__$s.jsonl" ] && continue
  $P/python -m rocketrt.run --source "$f" --log "$LOGS/${n}__$s.jsonl.part" > "$LOGS/${n}__$s.out" 2>&1 && mv "$LOGS/${n}__$s.jsonl.part" "$LOGS/${n}__$s.jsonl"
done
echo "clips $(ls "${SET}_clips"/*/clip_w*.mp4 | wc -l), tracker logs $(ls "$LOGS"/*.jsonl | wc -l)"
