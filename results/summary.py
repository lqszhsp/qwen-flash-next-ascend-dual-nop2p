"""Recompute medians from the eight anonymous rows (two warmups)."""
import json, math, statistics
from pathlib import Path
rows=json.loads(Path(__file__).with_name('production.json').read_text())
assert len(rows)==8
for n,base in ((16198,43.46498766525596),(32383,43.326809344999845)):
    group=[r for r in rows if r['tokens']==n]
    assert [r['window'] for r in group]==[-1,0,1,2]
    assert all(math.isclose(1/r['tpot'],r['decode'],rel_tol=1e-8) and
               math.isclose(r['wall']-r['ttft'],127*r['tpot'],abs_tol=0.03) for r in group)
    ttft,prefill,rate=[statistics.median(r[k] for r in group[1:]) for k in ('ttft','input_tps','decode')]
    print(f'{n}: TTFT {ttft:.3f}s, prefill {prefill:.2f}, decode {rate:.3f} tok/s, vs Idle43 {100*(rate/base-1):+.2f}%')
