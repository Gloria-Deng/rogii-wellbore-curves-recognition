from separation import partition
import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

def relink(curves,method):
    wins=partition(curves)
    rows={t:{i:(min(a[:,1].min() for a in parts),max(a[:,1].max() for a in parts)) for i,parts in d.items()} for t,d in wins.items()}
    revised={};n=0
    for t,d in wins.items():
        if len(d)<2:continue
        spans=rows[t]
        nearby=[sum(b-a>500 for a,b in rows[k].values()) for k in range(t-2,t+3) if k!=t and k in rows]
        refs=max([sum(a<=y<=b for a,b in spans.values()) for y in np.arange(80,1600,160)+t*1600])
        expected=max(refs,int(np.median(nearby)+.5) if nearby else 0)
        if len(d)<=expected and method=='balanced':continue
        ids=list(d);m=len(ids)
        cost=np.ones((m,2*m));cost[:,:m]=100
        for k,i in enumerate(ids):
            a,b=spans[i]
            if b>=1600*(t+1)-12:continue
            for l,j in enumerate(ids):
                c,e=spans[j];gap=c-b
                if i==j or gap<0 or gap>460 or e-a<500 or min(b-a,e-c)<48:continue
                if any(len(p)<2 or p[0,1]//1600!=p[-1,1]//1600 for p in d[i]+d[j]):continue
                u=max(d[i],key=lambda p:p[-1,1]);v=min(d[j],key=lambda p:p[0,1])
                dist=abs(u[-1,0]-v[0,0])
                med=abs(np.median(u[-16:,0])-np.median(v[:16,0]))
                score=(.65*dist+.35*med)/(34+.45*gap)+gap/1300
                if method=='balanced' and len(d)>expected:score*=.8
                cost[k,l]=score
        ri,rj=linear_sum_assignment(cost)
        links={}
        for s,k,l in sorted((cost[k,l],k,l) for k,l in zip(ri,rj) if l<m):
            if method=='balanced' and len(links)>=len(d)-expected:break
            if method=='unique':
                if np.sum(cost[k,:m]<s+.18)>1 or np.sum(cost[:,l]<s+.18)>1:continue
            links[ids[l]]=ids[k]
        for j,i in links.items():
            while i in links:i=links[i]
            revised[t,j]=i;n+=1
    out=defaultdict(list)
    for i,c in enumerate(curves):
        for a in c:
            t=int(a[0,1]//1600)
            out[revised.get((t,i),i)].append(a)
    return [sorted(c,key=lambda a:a[0,1]) for c in out.values()],n
