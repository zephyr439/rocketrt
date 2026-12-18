"""Check the AI labellers' files of a blind set (labels/A_<chunk>.json, B_<chunk>.json; chunks = the sheets split in three
as tools/blind_prep.sh prints them): parses, ids complete, values in range; A/B agreement on backlit yes/no.
usage: check_blind_labels.py outputs/backlight/blind9/w9"""
import collections, json, sys
from pathlib import Path
D = Path(sys.argv[1])
ids = sorted(json.loads((D / 'manifest.json').read_text()))
sheets = sorted({k.split('-')[0] for k in ids})
chunks = {i: [k for k in ids if k.split('-')[0] in sheets[i * len(sheets) // 3:(i + 1) * len(sheets) // 3]] for i in range(3)}
def bad(v):
    return not (v.get('light') in (0, 1, 2, 3) and v.get('dark') in (0, 1, 2) and v.get('blur') in (0, 1, 2)
                and isinstance(v.get('q'), int) and 0 <= v['q'] <= 10 and v.get('box') in ('ok', 'off') and v.get('scene') in ('S', 'G'))
ok, L = True, {'A': {}, 'B': {}}
for r in 'AB':
    for c, want in chunks.items():
        p = D / 'labels' / f'{r}_{c}.json'
        if not p.exists():
            print(p.name, 'MISSING'); ok = False; continue
        try:
            d = json.loads(p.read_text())
        except Exception as e:
            print(p.name, 'does not parse', e); ok = False; continue
        miss, extra, nb = set(want) - set(d), set(d) - set(want), [k for k, v in d.items() if bad(v)]
        print(f"{p.name}: {len(d)} ids, missing {len(miss)}, extra {len(extra)}, out of range {len(nb)}")
        ok &= not (miss or extra or nb); L[r].update(d)
ks = sorted(set(L['A']) & set(L['B']))
if ks:
    agree = sum((L['A'][k]['light'] >= 1) == (L['B'][k]['light'] >= 1) for k in ks)
    print(f"{len(ks)} tiles; backlit yes/no agreement {agree}/{len(ks)} = {100 * agree / len(ks):.1f} %; "
          f"2+ levels apart {sum(abs(L['A'][k]['light'] - L['B'][k]['light']) >= 2 for k in ks)}")
print('ALL OK' if ok else 'PROBLEMS')
