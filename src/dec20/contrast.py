import pandas as pd,numpy as np
from itertools import combinations
d=pd.read_csv('limits_by_well.csv')
rows=[]
for group in ['holdout','fresh']:
    s=d[d['set']==group].groupby(['id','version'],as_index=False).mean(numeric_only=True)
    for label,b in [('all',s),('dense',s[s.density>5])]:
        for first,second in [('H','D'),('H_position','D'),('H','H_no_join'),('H','H_no_add'),('H','F')]:
            a=b[b.version==first].set_index('id')
            other=b[b.version==second].set_index('id')
            delta=a.pq-other.pq
            ci=np.quantile(np.random.default_rng(20261220).choice(delta.values,(10000,len(delta))).mean(1),[.025,.975])
            rows.append([group,label,first,second,len(a),delta.mean(),*ci,(delta>1e-10).sum(),(delta< -1e-10).sum(),delta.min(),(a.mae-other.mae).mean()])
x=pd.DataFrame(rows,columns='set group first second n delta low high up down worst mae_delta'.split())
x.to_csv('contrast.csv',index=False);print(x.round(7).to_string(index=False))
