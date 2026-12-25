"""Reruns every experiment that uses telescope.py or breakout.py after the cell-width fix, with the settings of the original files. Output goes to results/width_fixed/ under the
same names, and nothing in results/ is overwritten. usage: rerun_width_fix.py PROCESSES"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out = 'results/width_fixed'; os.makedirs(out, exist_ok=True); N5, N4 = '400,800,1600,3200,6400', '400,800,1600,3200'; jobs = {}
def add(name, *cmds): jobs[name] = [c.split() for c in cmds]
add('e07_auto', f'e07_telescope.py 6 0 16 auto {N5}'); add('e07_levels', *(f'e07_telescope.py 6 0 8 {L} 1600' for L in range(0, 15, 2)))
for M, L in ((6, 12), (4, 8)):
    for s in (0, 1): add(f'e07_headline_M{M}_solver{s}', f'e07_telescope.py {M} {s} 8 0 {N5}', *(f'e07_telescope.py {M} {s} {n} {L} {N5}' for n in (4, 8, 16)))
add('e07_offset', *(f'e07_telescope.py 6 0 16 {L} {N5} {o}' for o in ('.3', '.5', '.77') for L in (0, 12)))
for q in ('gradient', 'waves', 'sphere', 'cylinder'): add(f'e10_{q}_M4', f'e10_general.py {q} 4 0 8 0 {N5}', f'e10_general.py {q} 4 0 16 8 {N5}'); add(f'e10_{q}_M6', f'e10_general.py {q} 6 0 8 0 {N5}', f'e10_general.py {q} 6 0 8 12 {N5}', f'e10_general.py {q} 6 0 16 12 {N5}')
add('e13_M4_L8_n16', f'e13_breakout.py 4 0 16 8 {N4}'); add('e13_M4_uniform', f'e13_breakout.py 4 0 8 0 {N5}'); add('e13_M6_L12_n16', f'e13_breakout.py 6 0 16 12 {N4}'); add('e13_M6_L12_n8', f'e13_breakout.py 6 0 8 12 {N5}'); add('e13_M6_uniform', f'e13_breakout.py 6 0 8 0 {N5}')
for N in N4.split(','): add(f'e14_wide_M4_{N}', f'e14_breakout_params.py 4 {N} 8 16 5.2'); add(f'e14_wide_M6_{N}', f'e14_breakout_params.py 6 {N} 12 16 5.2')
add('e14_zone', *(f'e14_breakout_params.py 6 800 12 8 {l}' for l in ('1.3', '2.6', '5.2', '10.4')), *(f'e14_breakout_params.py 6 1600 12 16 {l}' for l in ('1.3', '2.6')))
add('e15_robust', 'e15_robust.py'); add('e16_literature', *(f'e16_literature_case.py {t}' for t in os.environ.get('E16_TIMES', '0.12').split(','))); add('e18_blind', 'e18_blind.py')
def go(name):
    path = f'{out}/{name}.txt'
    if os.path.exists(path): return name, 'exists, skipped'
    text, bad = '', 0
    for c in jobs[name]:
        r = subprocess.run([sys.executable, '-X', 'utf8', *c], capture_output=True, text=True, env=os.environ | {'NUMBA_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}); text += f'# {" ".join(c)}\n'+r.stdout
        if r.returncode: bad += 1; text += 'FAILED: '+(r.stderr.strip().splitlines() or ['no message'])[-1]+'\n'
    open(path, 'w', encoding='utf8', newline='\n').write(text); return name, f'{bad} failed of {len(jobs[name])}'
if __name__ == '__main__':
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for name, state in pool.map(go, sorted(jobs, key=lambda k: not k.startswith(('e14', 'e13', 'e15')))): print(name, state, flush=True)
