from separation import *
from recovery import suggest,supplement
from continuity import relink

def detail(a,kind):
    if len(a)<8:return a
    x,y=a.T
    dy=np.diff(y)
    if (dy==4).mean()>.8:step=4
    elif (dy==2).mean()>.8:step=2
    else:return a
    if kind=='four' and step!=4:return a
    x0=x[1:-1];left=x0-x[:-2];right=x0-x[2:]
    valid=(dy[:-1]==step)&(dy[1:]==step)
    z=a.copy()
    k=(left-right)/(2*step)
    curvature=left+right
    offset=.08*curvature
    if kind=='mild':offset=.05*curvature
    if kind=='strong':offset=.16*curvature
    if kind=='turn':offset=.12*curvature*(left*right>0)
    if kind=='normal':offset=.15*curvature/np.hypot(k,1.)
    if kind=='multi':
        offset=.09*curvature
        offset[1:-1]+=.03*(2*x[2:-2]-x[:-4]-x[4:])
    if kind=='curve':
        offset=.12*curvature
        offset[1:-1]-=.012*(2*x[2:-2]-x[:-4]-x[4:])
    bound=1.65 if kind in ['strong','multi','normal','curve'] else 1.
    if kind=='conserve':bound=.65
    z[1:-1,0]+=np.clip(offset,-bound,bound)*valid
    return z.round(3)

def revise(c,mode,hints=None):
    merges=adds=changed=0
    for op in mode.split('+'):
        if op=='D':continue
        if op in ('balanced','unique','assign'):
            c,n=relink(c,op);merges+=n;continue
        if op in ('tight','shape','prior','wide','local','small'):
            c,n=connect(c,op);merges+=n
        elif op in ('votes','count','open','both','new','adj','rare'):
            c,n=supplement(c,hints,op);adds+=n
        else:
            f=reshape if op in ('edge','thick','cubic','midpoint') else detail
            out=[]
            for curve in c:
                arr=[]
                for a in curve:
                    z=f(a,op);arr.append(z)
                    if z is not a:changed+=len(z) if len(z)!=len(a) else np.count_nonzero(z[:,0]!=a[:,0])
                out.append(arr)
            c=out
    return c,(merges,adds,changed)
