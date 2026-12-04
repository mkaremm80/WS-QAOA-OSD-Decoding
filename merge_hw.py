"""Merge the two device-noise runs (frames 1-100 and 101-200, same frame list)."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent / 'results'
a = json.load(open(R / 'hw_noisy_K8_part1.json')); b = json.load(open(R / 'hw_noisy_K8_part2.json'))
n = a['n'] + b['n']
out = {'K': 8, 'n': n, 'S': a['S'], 'backend': a['backend'],
       'counts': {k: a['counts'][k] + b['counts'][k] for k in a['counts']},
       'p_ground_mean': {k: (a['p_ground_mean'][k] * a['n'] + b['p_ground_mean'][k] * b['n']) / n for k in a['p_ground_mean']},
       'note': 'frames 1-100 and 101-200 of the same BP-failure list, run in two processes'}
json.dump(out, open(R / 'hw_noisy_K8.json', 'w'), indent=1)
print(n, {k: round(v / n, 3) for k, v in out['counts'].items()})
