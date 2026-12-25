import numpy as np
from collections import defaultdict
from scipy.ndimage import uniform_filter1d as avg

def partition(curves):
    out=defaultdict(dict)
    for i,c in enumerate(curves):
        for a in c:
            t=(a[:,1]//1600).astype(int)
            for b in np.split(a,np.flatnonzero(t[1:]!=t[:-1])+1):
                out[int(b[0,1]//1600)].setdefault(i,[]).append(b)
    return out

def connect(curves,mode):
    wins=partition(curves)
    byid=defaultdict(set)
    for t,d in wins.items():
        for i in d:byid[i].add(t)
    parents=list(range(len(curves)))
    def root(i):
        while parents[i]!=i:i=parents[i]
        return i
    count=0
    for t,d in wins.items():
        if len(d)<2:continue
        spans={i:(min(a[:,1].min() for a in c),max(a[:,1].max() for a in c)) for i,c in d.items()}
        occupancy=sum(min(1,(b-a)/1300) for a,b in spans.values())
        nearby=[len(wins[k]) for k in range(t-2,t+3) if k in wins and k!=t]
        target=max(int(np.ceil(occupancy-.15)),int(np.median(nearby)+.5) if nearby else 0)
        options=[]
        for i,(x,y) in spans.items():
            if y>=1600*t+1590:continue
            for j,(l,r) in spans.items():
                if i==j or l-y < -2 or l-y>560 or r-x<320:continue
                if mode in ("shape","wide") and min(y-x,r-l)<48:continue
                a=d[i][-1];b=d[j][0]
                dx=abs(a[-1,0]-b[0,0]); gap=max(l-y,0)
                if mode=='tight':ok=dx<12+.12*gap and gap<=150
                elif mode=='shape':ok=dx<22+.35*gap and gap<=260
                elif mode=='prior':ok=dx<30+.5*gap and len(d)>target
                elif mode=='wide':ok=dx<38+.5*gap
                elif mode=='local':ok=dx<40+1.5*gap and gap<=100
                elif mode=='small':ok=dx<28+.45*gap and min(y-x,r-l)<420
                if ok:options.append((dx+.2*gap,i,j))
        used=set()
        for _,i,j in sorted(options):
            a,b=root(i),root(j)
            if a==b or ('e',i) in used or ('s',j) in used or byid[a]&byid[b]!={t}:continue
            if mode=='prior' and len(d)-len(used)//2<=target:break
            parents[b]=a
            byid[a]|=byid[b]
            used.update([('e',i),('s',j)])
            count+=1
    out=defaultdict(list)
    for i,c in enumerate(curves):out[root(i)].extend(c)
    return [sorted(c,key=lambda a:a[0,1]) for c in out.values()],count

def reshape(a,mode):
    if len(a)<8:return a
    x,y=a.T
    yi=np.floor(y)
    starts=np.r_[0,np.flatnonzero(np.diff(yi)!=0)+1]
    ends=np.r_[starts[1:]-1,len(x)-1]
    if len(starts)<6:return a
    z=a.copy()
    if len(starts)>.98*len(a):
        if mode not in ['cubic','midpoint','smooth','sharpen'] or not (np.diff(y)==4).mean()>.8:return a
        mid=(a[1:]+a[:-1])*.5
        corr=(x[1:-2]+x[2:-1]-x[:-3]-x[3:])/16
        if mode in ('cubic','midpoint'):
            if mode=='midpoint':corr=np.clip(corr,-1.5,1.5)*.65
            mid[1:-1,0]+=corr
            return np.vstack([np.stack([a[:-1],mid],1).reshape(-1,2),a[-1]]).round(3)
        z[1:-1,0]+=(1 if mode=='smooth' else -1)*np.clip((x[:-2]+x[2:]-2*x[1:-1])*.08,-1,1)
        return z.round(3)
    if mode in ['cubic','midpoint','smooth','sharpen']:return a
    u,v=starts,ends
    m=(x[u]+x[v])*.5
    h=yi[u]
    k=np.gradient(avg(m,5))/np.maximum(1,np.gradient(avg(h,5)))
    span=x[v]-x[u]
    s=np.sign(span)
    scale=np.hypot(1,k)
    width=abs(span)/scale
    freq=avg((u!=v).astype(float),25)
    active=(u!=v)&(freq>.24)
    excess=np.clip((width-4)*.25,0,1.5)
    dx=excess/scale
    dy=dx*k
    if mode=='vertical':dx=0;dy=.65*k/scale
    if mode=='edge':dx=np.clip((width-5)*.22,0,1.2);dy=0
    if mode=='thick':active &= freq>.65
    if mode=='restore':dx=-.45*dx;dy=-.45*dy
    if mode=='sparse':active &= freq<.65;dx=-.5*dx;dy=-.5*dy
    if mode=='tilt':dx=0;dy=np.clip(width*.14,0,1.)*k/scale
    if mode=='spread':dx=-np.clip(6-width,0,2)*.23/scale;dy=dx*k
    if mode=='depth':dx=0;dy=-.5*k/scale
    z[u,0]+=dx*s*active;z[v,0]-=dx*s*active
    z[u,1]-=dy*s*active;z[v,1]+=dy*s*active
    low=(y//1600)*1600
    z[:,1]=np.clip(z[:,1],low,low+1599.999)
    return z.round(3)
def change(curves,mode):
    edits=0
    for op in mode.split('+'):
        if op=='D':continue
        if op in ('tight','shape','prior','wide','local','small'):
            curves,n=connect(curves,op);edits+=n
        else:curves=[[reshape(a,op) for a in c] for c in curves]
    return curves,edits
