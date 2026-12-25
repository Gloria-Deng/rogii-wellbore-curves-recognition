"""Aggregate by unique well. Repeated predictions for one well stay together."""
import csv
from pathlib import Path
import numpy as np
from itertools import combinations

names={'A':'agreement','B':'tiny+same+direction','C':'across','D':'tiny+same+long+mix'}
files=['portfolio-dev','portfolio-m6dev','check-t45g1600','check-m6hold','check-t60g600','check-t75g1600']
def read(path):
    data={}
    for r in csv.DictReader(open(path+'.csv')):
        data.setdefault(r['id'],{})[r['method']]=[float(r[k]) for k in ['pq','pairs','miss','extra']]
    return data
data=[read(f) for f in files]
dev=sorted(data[0])
hold=sorted(data[2])
print('development',len(dev),'held out',len(hold),'overlap',len(set(dev)&set(hold)))
def matrix(rows,wells):
    return np.array([[rows[w][key] for key in ['base',*names.values()]] for w in wells])
train=np.stack([matrix(r,dev) for r in data[:2]])
test=np.stack([matrix(r,hold) for r in data[2:]])
datasets=[('development',train.mean(0)),('holdout',test.mean(0)),('combined',np.concatenate([train.mean(0),test.mean(0)]))]
datasets+=[(k,matrix(r,sorted(r))) for k,r in zip(files,data)]
with open('summary.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['set','version','wells','base','pq','delta','low95','high95','wins','losses','without_best','worst','pair_change','miss_change','extra_change'])
    for label,a in datasets:
        for j,key in enumerate(names,1):
            diff=a[:,j]-a[:,0]
            d=diff[:,0]
            ci=np.quantile(np.random.default_rng(1942).choice(d,(20000,len(d))).mean(1),[.025,.975])
            vals=[label,key,len(d),a[:,0,0].mean(),a[:,j,0].mean(),d.mean(),*ci,int((d>1e-7).sum()),int((d< -1e-7).sum()),(d.sum()-d.max())/(len(d)-1),min(d),*diff.mean(0)[1:]]
            out.writerow([round(float(v),8) if isinstance(v,np.floating) else v for v in vals])
with open('well_scores.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['id','set','average_curves','base_pq',*names])
    for label,ids,a in [('development',dev,train.mean(0)),('holdout',hold,test.mean(0))]:
        for w,v in zip(ids,a):
            wr.writerow([w,label,v[0,1]+v[0,2],*v[:,0]])
with open('stability.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['set','method','wells','all_improve','all_worse','median_delta','mean_delta'])
    for label,a in [('development',train),('holdout',test)]:
        for j,key in enumerate(names,1):
            d=a[:,:,j,0]-a[:,:,0,0]
            wr.writerow([label,key,d.shape[1],int(np.all(d>1e-7,axis=0).sum()),int(np.all(d< -1e-7,axis=0).sum()),np.median(d.mean(0)),d.mean()])
m=test.mean(0)
d=m[:,1:,0]-m[:,0:1,0]
print('correlation of gains on held-out wells',np.corrcoef(d.T).round(3))
print('mean best fixed',d.mean(0).max(),'mean best if known per well',d.max(1).mean())
print('searched',len(set(r['method'] for k in ['stroke-dev','topology-dev','normal-dev','combo-dev','flow-dev','portfolio-dev'] for r in csv.DictReader(open(k+'.csv')))-{'base'}))
with open('experiments.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['source','method','n','mean_gain','wins','losses','without_best'])
    for k in ['stroke-dev','topology-dev','normal-dev','combo-dev','flow-dev','portfolio-dev','transfer-m6dev','portfolio-m6dev']:
        rows=read(k)
        for key in rows[dev[0]]:
            if key=='base':continue
            d=np.array([r[key][0]-r['base'][0] for r in rows.values()])
            wr.writerow([k,key,len(d),d.mean(),int((d>1e-7).sum()),int((d< -1e-7).sum()),(d.sum()-d.max())/(len(d)-1)])
