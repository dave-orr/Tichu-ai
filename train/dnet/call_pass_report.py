import json, sys, math
from collections import defaultdict
def ci(k,n): p=k/n; return f"{100*p:.1f}% ± {196*math.sqrt(p*(1-p)/n):.1f}"
for f in sys.argv[1:]:
    rs=[json.loads(l) for l in open(f)]
    rs=[r for r in rs if 'next' in r]
    print(f"== {f}: {len(rs)} Small Tichu calls")
    for where in ('start of play','own turn'):
        sub=[r for r in rs if ((not r['my_turn']) or r['cards_played']==0) == (where=='start of play')]
    g=defaultdict(list)
    for r in rs:
        when='opening ask' if r['cards_played']==0 and not r['my_turn'] or r['cards_played']==0 and r['lead'] else 'before own turn'
        g[(r['next'])].append(r)
    for k,v in sorted(g.items()):
        n=len(v); s=sum(r['first'] for r in v); m=sum(r['margin'] for r in v)/n
        print(f"  next action {k:12s} {n:5d} ({100*n/len(rs):.1f}%)  made {ci(s,n)}  avg round margin {m:+.0f}")
    # pass with a legal play: how many plays were available, and partner called?
    p=[r for r in rs if r['next']=='pass']
    if p:
        print("   of the voluntary passes: partner had called:", sum(r['partner_called'] for r in p), " median legal plays:", sorted(r['n_plays'] for r in p)[len(p)//2])
    print("  by when the call came:")
    t=defaultdict(lambda: defaultdict(int))
    for r in rs:
        when='opening ask, no cards played yet' if r['cards_played']==0 else 'just before its own turn'
        t[when][r['next']]+=1; t[when]['all']+=1
    for w,d in t.items():
        print(f"   {w:34s} calls {d['all']:5d}: play {d['play']}, voluntary pass {d['pass']} ({100*d['pass']/d['all']:.1f}%), forced pass {d['forced_pass']}, bomb {d['bomb']}")
