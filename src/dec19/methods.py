import numpy as np
from scipy.ndimage import uniform_filter1d,median_filter
from geometry import adjust,gaps

def refine(a,op):
    if len(a)<5: return a
    x,y=a.T
    z=a.copy()
    h=y[2:]-y[:-2]
    p=x[1:-1]-x[:-2]
    q=x[1:-1]-x[2:]
    width=np.minimum(abs(p),abs(q))
    active=(p*q>0)&(h<=2)&(h>=0)
    if op in ('axis','perp','perpy','normal2','direction','oblique','symmetric','ramp','calm','localx','capped'):
        if not np.any(np.diff(y)==0):return a
        slope=np.gradient(uniform_filter1d(x,9))/np.maximum(.25,np.gradient(uniform_filter1d(y,9)))
        k=slope[1:-1].clip(-12,12)
        scale=np.hypot(1,k)
        level=uniform_filter1d(active.astype(float),9)
        if op=='normal2':k=(x[2:]-x[:-2])/np.maximum(1.,h);scale=np.hypot(1,k)
        disp=np.sign(p)*np.clip((width/scale-4)*.37,0,2)*active
        dx=-disp/scale
        dy=disp*k/scale
        if op=='axis':dy*=0
        if op=='perpy':dx*=0
        if op=='direction': dx*=0;dy=np.sign(p)*np.clip(width*.17,0,1.25)*k/scale*active
        if op=='oblique':dx*=0;dy=-np.sign(p)*np.clip(width*.17,0,1.25)*k/scale*active
        if op in ('symmetric','ramp','calm','localx','capped'):
            dy*=0
            chord=abs(p-q)
            weight=np.clip(1-chord/(abs(p)+abs(q)+1.),0,1)
            if op=='symmetric':amount=np.clip((width-5)*.4,0,3)*weight
            if op=='ramp':amount=np.clip((width-5)*.6,0,4)*weight*np.clip(level*2,0,1)
            if op=='calm':amount=np.clip((width-5)*.35,0,2)*np.clip((level-.35)*2,0,1)
            if op=='localx':amount=np.clip((width-5)*.3,0,2)*np.clip((18-width)/6,0,1)
            if op=='capped':amount=np.clip((width-6)*.25,0,1.5)*weight
            dx=-np.sign(p)*amount*active
        z[1:-1,0]+=dx
        low=(y[1:-1]//1600)*1600
        z[1:-1,1]=np.clip(y[1:-1]+dy,low,low+1599.999)
        return z.round(3)
    if op in ('consensus','agreement','mix'):
        if not np.any(np.diff(y)==0):return a
        first=refine(a,'perp')
        second=refine(a,'multiscale')
        third=refine(a,'across')
        if op=='consensus':return np.median(np.stack([first,second,third]),axis=0).round(3)
        if op=='agreement':
            axis=(first-a)*(second-a)>0
            return np.where(axis,(first+second)*.5,a).round(3)
        return (.45*first+.35*second+.20*third).round(3)
    if op in ('flow','multiscale','fine','blend','across','transport','shear','guard','paired'):
        if not np.any(np.diff(y)==0):return a
        u=np.r_[0,np.flatnonzero(np.diff(y)!=0)+1]
        v=np.r_[u[1:]-1,len(y)-1]
        if len(u)<5:return a
        cnt=v-u+1
        mid=(x[u]+x[v])*.5
        yy=y[u]
        def grad(w):
            return np.gradient(uniform_filter1d(mid,w))/np.maximum(.5,np.gradient(uniform_filter1d(yy,w)))
        fast=grad(3)
        slow=grad(9)
        k=.5*(fast+slow)
        scale=np.hypot(1,k)
        across=x[v]-x[u]
        unit=np.sign(across)
        span=abs(across)
        radius=span*.5/scale
        coherence=np.clip((1+fast*slow)/(np.hypot(1,fast)*np.hypot(1,slow)),0,1)
        amp=np.clip((radius-2.)*.65,0,2)
        if op=='flow':amp*=coherence
        if op=='multiscale':amp*=.4+.6*coherence
        if op=='fine':amp=np.clip((radius-1.5)*.5,0,1.5)
        if op=='guard':amp*=np.clip((uniform_filter1d((cnt>1).astype(float),17)-.25)*2,0,1)
        dx=amp/scale
        dy=(amp*k/scale).clip(-1.5,1.5)
        if op in ('transport','shear'):
            dx*=0
            dy=(np.clip(radius*.42,0,1.5)*k/scale)
            if op=='shear': dy*=coherence
        if op=='across':dx=np.clip(radius-2.,0,3)*scale.clip(1,2);dy*=0
        if op=='paired':dx=np.clip((span-6)*.34,0,2.5);dy=(np.clip(radius*.45,0,1.5)*k/scale)
        z[u,0]+=dx*unit
        z[v,0]-=dx*unit
        z[u,1]-=dy*unit
        z[v,1]+=dy*unit
        low=(y//1600)*1600
        z[:,1]=np.clip(z[:,1],low,low+1599.999)
        return z.round(3)
    if op=='extra': return adjust(a,'wide')
    if op in ('tangent','center','thick','tilt','repeat','span'):
        base=np.clip((width-4)*.36,0,2.5)
        if op=='tangent':
            base*=np.clip(1-abs(p-q)/(abs(p)+abs(q)+1),0,1)
        if op=='center':
            base=np.clip((width-3)*.48,0,5)
        if op=='thick':
            base=np.clip((width-7)*.38,0,4)
        if op=='tilt':
            base=np.clip((width/np.hypot(1,(p-q)/np.maximum(1.,h))-3)*.4,0,2)
        if op=='repeat':
            base*=np.clip((uniform_filter1d(active.astype(float),11)-.3)*2,0,1)
        if op=='span':
            base=np.clip((width-5)*.38,0,3)
            active=(p*q>0)&(h>=0)&(h<=4)&((y[1:-1]==y[:-2])|(y[1:-1]==y[2:]))
        z[1:-1,0]-=np.where(active,np.sign(p)*base,0.)
    elif op in ('rowmean','parallel','median'):
        u=np.r_[0,np.flatnonzero(np.diff(y)!=0)+1]
        v=np.r_[u[1:]-1,len(y)-1]
        if len(u)<3:return a
        d=x[v]-x[u]
        mid=(x[v]+x[u])*.5
        if op=='rowmean':
            j=np.sign(d)*np.clip((abs(d)-5)*.3,0,2.)
            z[u,0]+=j
            z[v,0]-=j
        else:
            target=median_filter(mid,3) if op=='median' else uniform_filter1d(mid,3)
            off=np.clip((target-mid)*.4,-1.5,1.5)*(u<v)
            off[0]=off[-1]=0.
            z[:,0]+=np.repeat(off,v-u+1)
    elif op in ('up','down','right','left'):
        if op in ('up','down'):
            low=(y//1600)*1600
            z[:,1]=np.clip(y+(.5 if op=='down' else -.5),low,low+1599.999)
        else:z[:,0]+= .5 if op=='right' else -.5
    else:raise ValueError(op)
    return z.round(3)

def apply(curves,mode):
    for op in mode.split('+'):
        if op=='base':continue
        if op in ('fit','half','softfit'):
            from learn import learned
            strength={'fit':1.,'half':.5,'softfit':.25}[op]
            curves=[[learned(a,strength) for a in c] for c in curves]
            continue
        if op.startswith(('stub','speck','close')) or op in ('same','reverse','side','long','slope','tiny'):
            curves=structure(curves,op)
            continue
        curves=[[refine(a,op) for a in c] for c in curves]
    return curves
def structure(curves,op):
    out=[]
    for c in curves:
        dense=[len(a)>=4 and np.any(np.diff(a[:,1])==0) for a in c]
        parts=[]
        if op.startswith('stub') or op.startswith('speck'):
            by={}
            for a,d in zip(c,dense):
                lo=int(a[:,1].min()//1600)
                hi=int(a[:,1].max()//1600)
                for w in range(lo,hi+1):
                    by.setdefault(w,[]).append((a,d))
            drop=set()
            for w,items in by.items():
                if any(not d or int(a[:,1].min()//1600)!=int(a[:,1].max()//1600) for a,d in items):continue
                h=sum(np.ptp(a[:,1]) for a,d in items)
                if op.startswith('stub') and h<int(op[4:]):drop.update(id(a) for a,d in items)
                if op.startswith('speck') and sum(len(a) for a,d in items)<int(op[5:]):drop.update(id(a) for a,d in items)
            parts=[a for a in c if id(a) not in drop]
        elif op.startswith('close') or op in ('same','reverse','side','long','slope','tiny'):
            prev=False
            for a,d in zip(c,dense):
                if parts and (d or prev):
                    b=parts[-1]
                    dx,dy=a[0]-b[-1]
                    same=a[0,1]//1600==b[-1,1]//1600
                    if same:
                        if op.startswith('close'):join=0<dy<=int(op[5:]) and abs(dx)<12+1.5*dy and prev and d
                        if op=='same':join=-2<=dy<=0 and abs(dx)<25
                        if op=='reverse':join=-16<=dy<=0 and abs(dx)<18+abs(dy)
                        if op=='side':join=0<dy<=90 and abs(dx)<=12+3*dy
                        if op=='tiny':join=0<dy<=48 and abs(dx)<=14+5*dy
                        if op=='long':join=0<dy<=300 and abs(dx)<=36+.25*dy and prev and d
                        if op=='slope':join=0<dy<=180 and abs(dx)<=20+dy and prev and d and len(b)+len(a)>150
                        if join:
                            parts[-1]=np.concatenate((b,a))
                            prev=d or prev
                            continue
                parts.append(a)
                prev=d
        else:raise ValueError(op)
        if parts:out.append(parts)
    return out

