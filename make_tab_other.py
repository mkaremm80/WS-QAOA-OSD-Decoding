import json
from stats_rev import mcnemar
R='results/'
cols=[('ccsds128_2.5','CCSDS, 2.5~dB'),('ccsds128_3.0','CCSDS, 3.0~dB'),('ccsds128_3.5','CCSDS, 3.5~dB'),('nr160_2.5','5G NR, 2.5~dB'),('wimax576_2.0','WiMAX, 2.0~dB')]
F={};N={}
for key,_ in cols:
    if key=='ccsds128_3.0':
        a=json.load(open(R+'budget3m_K12.json')); b=json.load(open(R+'budget3x_K12.json'))
        f=dict(a['flags']); f.update(b['flags']); N[key]=a['n_fail']
    else:
        d=json.load(open(R+f'budget4_{key}.json')); f=d['flags']; N[key]=d['n_fail']
    F[key]=f
rows=[('OSD-1 ($L=13$)','OSD1'),('OSD-2 ($L=79$)','OSD2'),('Exhaustive ($L=4096$)','EXH'),None,
 ('BP-ranked list','PRIL_33'),('Beam search','BEAM_33'),('Best-first search','BF_33'),('Metropolis search','MH_33'),
 ('Simulated annealing','SA_33'),('Cross-entropy','CE_33'),('BP-marginal sampling','PRI_32'),None,
 ('WS-QAOA, $p=2$','WS2_32'),('WS-QAOA, $p=4$','WS4_32'),('WS ramp, $p=6$','LR6_32')]
out=[]
out.append('Method & '+' & '.join(c[1] for c in cols)+r'\\')
out.append('BP failures & '+' & '.join(str(N[c[0]]) for c in cols)+r'\\')
out.append(r'\midrule')
for r in rows:
    if r is None: out.append(r'\midrule'); continue
    out.append(r[0]+' & '+' & '.join(f"{F[c[0]][r[1]].count('1')/N[c[0]]:.3f}" for c in cols)+r'\\')
out.append(r'\midrule')
def fp(p):
    if p>=0.01: return f'{p:.2f}'
    import math; e=math.floor(math.log10(p)); m=p/10**e
    return f'${m:.1f}\\times10^{{{e}}}$'
for A,lab in (('WS4_32','$p$, WS-QAOA $p=4$ vs.'),):
    for B,bl in (('PRIL_33','BP-ranked list'),('BEAM_33','beam'),('BF_33','best-first'),('OSD2','OSD-2')):
        out.append(f'{lab} {bl} & '+' & '.join(fp(mcnemar(F[c[0]][A],F[c[0]][B])[2]) for c in cols)+r'\\')
print('\n'.join(out))
