import numpy as np
from separation import partition
from collections import defaultdict

def profile(parts,t):
    a=np.concatenate(parts)
    rows=((a[:,1]-1600*t)//4).astype(int).clip(0,399)
    count=np.bincount(rows,minlength=400)
    return np.where(count,np.bincount(rows,weights=a[:,0],minlength=400)/np.maximum(1,count),np.nan)

def profiles(wins):
    return {t:np.stack([profile(p,t) for p in win.values()]) for t,win in wins.items()}

def endmatch(x,side,others):
    if others is None:return False
    a=slice(0,12) if side<0 else slice(-12,None)
    b=slice(-12,None) if side<0 else slice(0,12)
    v=x[a];v=v[np.isfinite(v)]
    if len(v)<6:return False
    z=others[:,b]
    return bool(np.any((np.abs(z-np.median(v))<28).sum(1)>=5))

def suggest(main,second):
    wins=partition(main); alt=partition(second)
    p=profiles(wins);q=profiles(alt)
    hints=[]
    for t,y in q.items():
        if t not in p:continue
        x=p[t];n=np.isfinite(x).sum(1);m=np.isfinite(y).sum(1)
        counts=[(np.isfinite(p[k]).sum(1)>165).sum() for k in range(t-2,t+3) if k!=t and k in p]
        target=int(np.median(counts)+.5) if counts else 0
        dense=max(target,(n>165).sum(),(m>165).sum())>=5
        if not dense:continue
        deficit=target-(n>165).sum()
        options=[]
        for j in np.flatnonzero(m>=220):
            v=y[j]
            dist=np.abs(x-v)
            near=(dist<=9).sum(1)
            coinc=near/np.maximum(1,np.minimum(n,m[j]))
            if (coinc[n>=90]>.55).any():continue
            novelty=1-(dist<=12).any(0).sum()/m[j]
            if novelty<.30:continue
            if any((np.abs(v-w)<10).sum()>.6*m[j] for w in y[:j]):continue
            ends=sum(endmatch(v,i,p.get(t+i)) for i in [-1,1])
            parts=list(alt[t].values())[j]
            options.append((ends,novelty,m[j],j,parts))
        for rank,(ends,nov,span,j,parts) in enumerate(sorted(options,reverse=True)):
            hints.append((t,rank,ends,nov,span,deficit,(m>165).sum()-(n>165).sum(),parts))
    return hints

def supplement(curves,hints,op):
    slots=defaultdict(list);n=0
    for t,rank,ends,nov,span,deficit,lead,parts in hints:
        if op=='both':ok=ends==2 and nov>.5 and span>=310
        elif op=='adj':ok=ends>=1 and nov>.5 and rank<deficit and span>=285
        elif op=='votes':ok=rank<min(deficit,lead) and nov>.55 and span>=310
        elif op=='rare':ok=ends>=1 and nov>.72 and span>=330 and lead>rank
        elif op=='new':ok=nov>.65 and span>=320 and rank<lead
        elif op=='count':ok=nov>.4 and span>=250 and rank<deficit
        elif op=='open':ok=nov>.5 and span>=280 and rank<2
        else:raise ValueError(op)
        if ok and rank<2:slots[rank].extend(parts);n+=1
    return curves+[sorted(s,key=lambda a:a[0,1]) for s in slots.values()],n

def split(curves,other):
    wins=partition(curves);p=profiles(partition(other))
    moves=defaultdict(dict)
    for t,b in wins.items():
        if t not in p or len(p[t])<5:continue
        y=p[t]
        for i,parts in b.items():
            if len(parts)<2:continue
            strong=[]
            for a in parts:
                if len(a)<30 or a[0,1]//1600!=a[-1,1]//1600 or np.ptp(a[:,1])<225:continue
                v=profile([a],t)
                hits=(abs(y-v)<9).sum(1)
                j=np.argmax(hits)
                if hits[j]>.7*np.isfinite(v).sum() and np.partition(hits,-2)[-2]<.3*hits[j]:
                    strong.append((len(a),j,a))
            strong.sort(key=lambda a:-a[0])
            for _,j,a in strong[1:]:
                k=strong[0][1]
                if j==k or (abs(y[j]-y[k])>16).sum()<165:continue
                moves[i][(a[0,0],a[0,1],len(a))]=(t,j)
    out=[];extra=defaultdict(list);n=0
    for i,c in enumerate(curves):
        keep=[]
        for a in c:
            key=(a[0,0],a[0,1],len(a))
            if key in moves[i]:extra[moves[i][key]].append(a);n+=1
            else:keep.append(a)
        if keep:out.append(keep)
    return out+list(extra.values()),n
