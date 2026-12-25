"""Old against new after the cell-width fix: shock error in percent for every run in results/width_fixed/. usage: compare_width_fix.py"""
import glob, re, collections
def rows(files):
    D = collections.OrderedDict()
    for f in files:
        off = ''; head = ''
        for l in open(f, encoding='utf8'):
            m = re.match(r'# e07_telescope.py \S+ \S+ \S+ \S+ \S+ (\S+)', l) or re.match(r'jump at (\S+)', l)
            if m: off = f' jump at {m[1]}'; continue
            if l.startswith('#'): off = ''
            m = re.match(r'(\w+) M=(\S+) solver=(\d) n0=(\d+): reference', l) or re.match(r'(M)=(\S+?): shocked gas', l)
            if m: head = f'{m[1]} M={m[2]} solver={m[3]} n0={m[4]}' if m.lastindex > 2 else f'breakout M={m[2]}'; continue
            n = re.search(r'N= *(\d+)', l); e = re.search(r'shock ([+-][\d.]+)', l) or re.search(r'error/distance ([+-][\d.]+)', l); L = re.search(r'L= *(\d+)', l); q = re.search(r'n0= *(\d+)', l); lf = re.search(r'left=(\S+?):', l)
            if not (n and e and L): continue
            key = (head if l.startswith('  ') else re.match(r'M=\S+( solver=\d)?', l)[0]+(' breakout' if lf else '')) + (f' n0={q[1]}' if q and 'n0' not in head[-6:] else '')+f' L={L[1]}'+(f' left={lf[1]}' if lf else '')+(off if 'solver' in l else '')
            D.setdefault((key, int(n[1])), float(e[1])*100)
    return D
new = rows(sorted(glob.glob('results/width_fixed/*.txt'))); old = rows([f for f in sorted(glob.glob('results/e*.txt'))]); K = collections.OrderedDict()
for k, n in new: K.setdefault(k, []).append(n)
for k, Ns in K.items(): print(f'{k:46s}', ' | '.join(f'{n}: {old.get((k, n), float("nan")):+.2f} -> {new[k, n]:+.2f}' for n in sorted(set(Ns))))
