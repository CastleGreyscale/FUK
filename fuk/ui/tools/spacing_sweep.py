"""Snap hard-coded padding/margin/gap values in FUK's CSS to the spacing scale.

    python fuk/ui/tools/spacing_sweep.py fuk/ui/src/styles           # report
    python fuk/ui/tools/spacing_sweep.py fuk/ui/src/styles --write   # rewrite
    python fuk/ui/tools/spacing_sweep.py fuk/ui/src/styles --check   # exit 1 if any

Every value from 2px to 48px becomes the nearest step of the scale in
variables.css (ties go to the smaller step). Left alone: 0, auto, negatives,
em/%, hairlines under 2px, and anything already using var() or calc().
"""
import re, sys, collections
from pathlib import Path
SCALE = {2: '--spacing-2xs', 4: '--spacing-xs', 6: '--spacing-xs-sm', 8: '--spacing-sm', 12: '--spacing-md',
         16: '--spacing-lg', 24: '--spacing-xl', 32: '--spacing-2xl', 48: '--spacing-3xl'}
STEPS = sorted(SCALE)
DECL = re.compile(r'^(\s*)((?:padding|margin|gap|row-gap|column-gap)(?:-[a-z]+)*)(\s*:\s*)([^;{}]+)(;.*)$')
NUM = re.compile(r'^(\d*\.?\d+)(rem|px)$')
def snap(tok, stats):
    m = NUM.match(tok)
    if not m: return tok
    px = float(m.group(1)) * (16 if m.group(2) == 'rem' else 1)
    if px < 1.5 or px > 48: return tok
    best = min(STEPS, key=lambda s: (abs(s - px), s))   # nearest; ties go to the smaller step
    stats[(tok, best)] += 1
    return f'var({SCALE[best]})'
def sweep(path, stats):
    out, changed = [], 0
    for line in path.read_text().splitlines(keepends=True):
        m = DECL.match(line.rstrip('\n'))
        if m and 'var(' not in m.group(4) and 'calc(' not in m.group(4):
            toks = m.group(4).split()
            new = ' '.join(snap(t, stats) for t in toks)
            if new != m.group(4):
                line = f'{m.group(1)}{m.group(2)}{m.group(3)}{new}{m.group(5)}\n'; changed += 1
        out.append(line)
    return ''.join(out), changed
root = Path(sys.argv[1]); write = '--write' in sys.argv; check = '--check' in sys.argv
stats = collections.Counter(); total = 0
for f in sorted(root.rglob('*.css')):
    text, n = sweep(f, stats); total += n
    if write and n: f.write_text(text)
print('declarations changed:', total)
for (tok, px), n in sorted(stats.items(), key=lambda x: -x[1])[:30]: print(f'{n:4} {tok:>8} -> {px}px')
if check and total:
    sys.exit(1)
