# Summarise examples/style_diff output: python train/dnet/style_report.py FILE.jsonl ("net4" = bot A, "net3" = bot B)
import json, sys, math
from collections import defaultdict
rows=[json.loads(l) for l in open(sys.argv[1])]
def phase(r):
    m=max(r['my'],r['th'])
    return '0-499' if m<500 else ('500-799' if m<800 else '800+')
def ci(k,n): 
    p=k/n if n else 0; return f"{100*p:5.1f}% ± {196*math.sqrt(max(p*(1-p),1e-9)/n) if n else 0:4.1f} (n={n})"
print("== agreement (same choice) by kind and phase (pooled over who plays)")
agg=defaultdict(lambda:[0,0])
for r in rows:
    if r['k']=='round': continue
    for key in [(r['k'],'all'),(r['k'],phase(r))]:
        agg[key][0]+=r['same']; agg[key][1]+=1
for k in sorted(agg): print(k, ci(*agg[k]))
print("== play agreement by phase, lead vs follow, and leading/trailing near the end")
agg=defaultdict(lambda:[0,0])
for r in rows:
    if r['k']!='play': continue
    ph=phase(r)
    agg[(ph,'lead' if r['lead'] else 'follow')][0]+=r['same']; agg[(ph,'lead' if r['lead'] else 'follow')][1]+=1
    if ph=='800+':
        d='ahead' if r['my']>r['th'] else 'behind'
        agg[('800+',d)][0]+=r['same']; agg[('800+',d)][1]+=1
for k in sorted(agg): print(k, ci(*agg[k]))
print("== disagreeing plays: passes (main pass, other play / reverse)")
c=defaultdict(int)
for r in rows:
    if r['k']=='play' and not r['same']:
        c[(r['w'],phase(r),r['a_pass'],r['b_pass'])]+=1
for k in sorted(c): print(k,c[k])
# calls: per hand, each net's answer. Grand: one ask per hand. Small: first ask (before play) per hand.
print("== call rates on the same hands: net4 vs net3 (asked on identical views)")
for kind in ('grand','small'):
    t=defaultdict(lambda:[0,0,0,0])  # n, net4 yes, net3 yes, disagree
    seen=set()
    for r in rows:
        if r['k']!=kind: continue
        key=(r['w'],r['g'],r['r'],r['s'])
        if kind=='small':
            if key in seen: continue  # first ask only
            seen.add(key)
        a4 = r['main'] if r['w']=='a' else r['other']
        a3 = r['other'] if r['w']=='a' else r['main']
        for p in ('all',phase(r)):
            x=t[p]; x[0]+=1; x[1]+=a4; x[2]+=a3; x[3]+=(a4!=a3)
    for p in ('all','0-499','500-799','800+'):
        n,y4,y3,d=t[p]
        if n: print(kind,'first ask' if kind=='small' else '',p,f"n={n} net4 {100*y4/n:.1f}% net3 {100*y3/n:.1f}% differ {100*d/n:.1f}%")
print("== calls actually made and success (caller out first), by who played all seats")
t=defaultdict(lambda:[0,0,0])
nh=defaultdict(int)
for r in rows:
    if r['k']!='round': continue
    who='net4' if r['w']=='a' else 'net3'
    for p in ('all',phase(r)):
        nh[(who,p)]+=1
        if r['call']!='none':
            x=t[(who,r['call'],p)]; x[0]+=1; x[1]+=r['first']
for who in ('net4','net3'):
    for c in ('grand','small'):
        for p in ('all','0-499','500-799','800+'):
            n,k,_=t[(who,c,p)]
            if nh[(who,p)]: print(who,c,p,f"calls per 100 hands {100*n/nh[(who,p)]:.1f} (n={n} of {nh[(who,p)]} hands)", f"success {ci(k,n)}" if n else "")
