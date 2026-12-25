"""Compare curve density, tail risk, method agreement and per-window score limits."""
import csv
from pathlib import Path
import numpy as np
from itertools import combinations
from summarize import datasets,names,train,test,dev,hold
all_names=['base',*names]
with open('density.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['set','mean_annotations','n','version','mean_score','delta','improved','worse','worst','best'])
    for label,a in datasets[:3]:
        cnt=a[:,0,1]+a[:,0,2]
        for desc,mask in [('1-2',cnt<=2),('2-5',(cnt>2)&(cnt<=5)),('5+',cnt>5)]:
            if not mask.any():continue
            for j,m in enumerate(names,1):
                d=a[mask,j,0]-a[mask,0,0]
                wr.writerow([label,desc,len(d),m,a[mask,j,0].mean(),d.mean(),sum(d>1e-7),sum(d< -1e-7),d.min(),d.max()])
with open('comparison.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['set','version','vs','delta','low95','high95','wins','losses','mean_gain_excluding_best_quarter','mean_of_worst_10_percent'])
    for label,a in datasets[:3]:
        for i,j in combinations(range(5),2):
            d=a[:,j,0]-a[:,i,0]
            ci=np.quantile(np.random.default_rng(882).choice(d,(20000,len(d))).mean(1),[.025,.975])
            wr.writerow([label,all_names[j],all_names[i],d.mean(),*ci,sum(d>1e-7),sum(d< -1e-7),np.sort(d)[:int(.75*len(d))].mean(),np.sort(d)[:int(np.ceil(.10*len(d)))].mean()])
with open('upper.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow(['set','version','score','perfect_current_pairs','perfect_same_counts','count_loss','matching_loss','shape_loss'])
    for label,idx in [('development',0),('holdout',1)]:
        rows=[]
        for path in (['bounds-dev.csv','bounds-m6dev.csv'] if idx==0 else ['bounds-t45g1600.csv','bounds-m6hold.csv']):
            rows.extend(list(csv.DictReader(open(path))))
        for version,op in [('base','base'),*names.items()]:
            nums=np.mean([[float(r[k]) for k in ('pq','paired','count')] for r in rows if r['method']==op],axis=0)
            p,m,c=nums
            wr.writerow([label,version,*nums,1-c,c-m,m-p])

