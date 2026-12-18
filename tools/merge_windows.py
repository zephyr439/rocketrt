"""Merge the per-region windows_<R>.json of a collection-6 set into <set>/windows.json (the format tools/cut_windows.py
reads). For the BLIND set (--blind) only counts are printed: no names, no notes.
usage: merge_windows.py data/bl_dev6            (prints every entry)
       merge_windows.py data/test_web6 --blind  (prints counts only)"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

FFPROBE = str(Path(sys.executable).parent / "ffprobe")


def dur(f):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def main():
    root, blind = Path(sys.argv[1]), "--blind" in sys.argv
    merged, problems = {}, []
    for p in sorted(root.glob("windows_*.json")):
        for k, v in json.loads(p.read_text()).items():
            if k in merged:
                problems.append(f"duplicate key ({p.name})" if blind else f"duplicate key {k} ({p.name})")
            merged[k] = v
    for k, v in merged.items():
        f = root / v["file"]
        d = dur(f) if f.exists() else None
        if d is None:
            problems.append("missing / undecodable file" if blind else f"{k}: missing / undecodable {v['file']}")
            continue
        for w in v["windows"]:
            if not (0 <= w["start"] < w["end"] <= d + 0.05):
                problems.append("window outside clip" if blind else f"{k}: window {w['start']}-{w['end']} vs {d:.1f}s")
    (root / "windows.json").write_text(json.dumps(merged, ensure_ascii=False, indent=1))
    launches = {v.get("launch_id", k): v["scene"] for k, v in merged.items()}
    secs = Counter()
    for v in merged.values():
        for w in v["windows"]:
            secs[w.get("scene", v["scene"])] += w["end"] - w["start"]
    print(f"{root}: {len(merged)} files, {len(launches)} launches, by scene {dict(sorted(Counter(launches.values()).items()))}")
    print("useful seconds by window scene:", {s: round(x, 1) for s, x in sorted(secs.items())})
    if not blind:
        for k, v in sorted(merged.items()):
            print(f"  {k:55s} {v['scene']}  {v.get('resolution', '?'):>9s}  "
                  f"{sum(w['end'] - w['start'] for w in v['windows']):5.1f}s  {v['launch'][:60]}")
    print("problems:", len(problems))
    for x in problems:
        print("  ", x)


if __name__ == "__main__":
    main()
