#!/bin/bash
# One blind-test generation, everything before the AI labellers (README 2.4.8 / 2.4.14 procedure):
#   freeze the judge (copy + sha1, before any look), merge the collectors' windows (counts only), cut the windows into
#   clips, tracker logs (rocketrt.run --log, stands in for the client's YOLO), blind rubric sheets (no machine output).
# usage: tools/blind_prep.sh <set, e.g. test_web9> <work dir, e.g. outputs/backlight/blind9> <sheet prefix, e.g. P> <seed>
# then: AI labellers A and B on the sheets (3 chunks each, GUIDE.md), tools/check_blind_labels.py <work>/<w>,
#       tools/make_disagree_sheets.py <work>/<w>, labeller C, tools/eval_clear_cases.py --module <frozen> --sets <work>/<w>
set -e
P=/home/zephyr/miniconda3/envs/recog/bin
cd /home/zephyr/2026/recog
SET=$1; W=$2; PFX=$3; SEED=$4; SUB=w${SET#test_web}
mkdir -p "$W"
cp rocketrt/backlight.py "$W/backlight_frozen.py"
echo "$(sha1sum "$W/backlight_frozen.py")  git $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- rocketrt/backlight.py || echo ' + local changes')" > "$W/FROZEN.txt"
echo "judge frozen $(date -I) before any look at data/$SET" >> "$W/FROZEN.txt"
cat "$W/FROZEN.txt"
[ -f "data/$SET/windows.json" ] || $P/python tools/merge_windows.py "data/$SET" --blind
$P/python tools/cut_windows.py "data/$SET" "data/${SET}_clips" > "$W/cut.log" 2>&1
echo "clips: $(ls data/${SET}_clips/*/clip_w*.mp4 | wc -l)"
mkdir -p "$W/tracklogs"
for f in data/${SET}_clips/*/clip_w*.mp4; do
  n=$(basename "$(dirname "$f")"); s=$(basename "$f" .mp4)
  [ -f "$W/tracklogs/${n}__$s.jsonl" ] && continue
  $P/python -m rocketrt.run --source "$f" --log "$W/tracklogs/${n}__$s.jsonl.tmp" > "$W/tracklogs/${n}__$s.out" 2>&1 \
    && mv "$W/tracklogs/${n}__$s.jsonl.tmp" "$W/tracklogs/${n}__$s.jsonl"
done
echo "tracker logs: $(ls $W/tracklogs/*.jsonl | wc -l)"
$P/python -W ignore tools/make_blind_rubric_sheets.py --clips "data/${SET}_clips" --windows "data/${SET}_clips/windows.json" \
  --logs "$W/tracklogs" --out "$W/$SUB" --prefix "$PFX" --seed "$SEED" 2>&1 | tail -1
cp outputs/backlight/blind8/GUIDE.md "$W/GUIDE.md"
mkdir -p "$W/$SUB/labels"
$P/python -c "
import json; m = json.load(open('$W/$SUB/manifest.json')); ids = sorted(m); sheets = sorted({k.split('-')[0] for k in ids})
c = [sheets[i * len(sheets) // 3:(i + 1) * len(sheets) // 3] for i in range(3)]
print(len(ids), 'tiles,', len({v['video'] for v in m.values()}), 'videos,', len(sheets), 'sheets')
for i, s in enumerate(c): print(f'chunk {i}: {s[0]}..{s[-1]}', sum(k.split('-')[0] in s for k in ids), 'tiles')"
