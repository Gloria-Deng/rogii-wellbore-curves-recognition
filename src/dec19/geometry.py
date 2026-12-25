"""Refine repeated samples of a single stroke in image coordinates."""
import numpy as np

def ends(a):
    y=a[:,1]
    starts=np.r_[0, np.flatnonzero(y[1:]!=y[:-1])+1]
    return starts,np.r_[starts[1:]-1,len(y)-1]

def adjust(a,mode):
    if len(a)<4 or mode=='base':
        return a
    x,y=a.T
    if mode.startswith('row'):
        l,r=ends(a)
        good=r>l
        if not good.any(): return a
        l,r=l[good],r[good]
        span=np.abs(x[r]-x[l])
        s=np.sign(x[r]-x[l])
        if mode=='row1': step=np.minimum(1.,span*.25)
        if mode=='row2': step=np.minimum(2.,span*.4)
        if mode=='rowout': step=-np.minimum(1.,span*.25)
        if mode=='rownarrow': step=np.minimum(1.5,span*.35)*np.clip((16-span)/8,0,1)
        z=a.copy()
        z[l,0]+=s*step
        z[r,0]-=s*step
        return z
    if mode.startswith('bend'):
        z=a.copy()
        d=(x[:-2]+x[2:])*.5-x[1:-1]
        scale={'bend1':1.,'bendout':-1.}[mode]
        z[1:-1,0]+=scale*np.clip(.25*d,-1,1)
        return z
    if mode in ('stripe','inset','local','soft'):
        before=x[1:-1]-x[:-2]
        after=x[1:-1]-x[2:]
        height=y[2:]-y[:-2]
        # Both sides of a stroke can generate a vertex at the same depth.
        flip=(before*after>0)&(height>=0)&(height<=2)
        width=np.minimum(abs(before),abs(after))
        shift=np.sign(before)*np.clip(.35*width,0,1.6)
        if mode=='inset': shift*=np.clip((18-width)/8,0,1)
        if mode=='local':
            shift*=np.clip((25-abs(x[2:]-x[:-2]))/18,0,1)
            shift*=np.clip((22-width)/12,0,1)
        if mode=='soft': shift*=.5
        z=a.copy()
        z[1:-1,0]-=np.where(flip,shift,0)
        return z
    if mode in ('wide','flank','normal','ribbon','turn'):
        d1=x[1:-1]-x[:-2]
        d2=x[1:-1]-x[2:]
        h=y[2:]-y[:-2]
        active=(h>=0)&(h<=2)&(d1*d2>0)
        width=np.minimum(abs(d1),abs(d2))
        if mode=='normal':
            width=width/np.hypot(1.,(x[2:]-x[:-2])/np.maximum(1,h))
        if mode=='ribbon':
            from scipy.ndimage import percentile_filter
            width=percentile_filter(width,30,size=13)
        if mode=='flank': width=.5*(abs(d1)+abs(d2))
        amount=np.clip((width-5.)*.32,0,2.)
        if mode=='turn': amount=np.clip((width-8.)*.25,0,3.)
        z=a.copy()
        z[1:-1,0]-=np.where(active,np.sign(d1)*amount,0)
        return z
    raise ValueError(mode)

def gaps(parts,mode):
    out=[]
    for a in parts:
        if out:
            b=out[-1]
            dx,dy=a[0]-b[-1]
            same=a[0,1]//1600==b[-1,1]//1600
            if same and dy>0:
                if mode=='initial': join=(dy<=52 and abs(dx)<=7+.6*dy) or (dy<=28 and abs(dx)<=9+2.8*dy)
                elif mode=='bridge': join=dy<=90 and abs(dx)<=9+dy
                elif mode=='steep': join=dy<=45 and abs(dx)<=12+4*dy
                elif mode=='taper': join=dy<=120 and abs(dx)<=min(10+3*dy,60)
                elif mode=='reach': join=dy<=160 and abs(dx)<=12+1.6*dy
                elif mode=='link': join=dy<=90 and abs(dx)<=12+3*dy
                elif mode=='dense':
                    join=dy<=90 and abs(dx)<=12+3*dy and np.any(np.diff(b[:,1])==0) and np.any(np.diff(a[:,1])==0)
                if join:
                    out[-1]=np.concatenate((b,a))
                    continue
        out.append(a)
    return out
