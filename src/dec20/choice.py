import numpy as np,pandas as pd
from itertools import combinations
a=pd.read_csv('scores.csv',dtype={'id':str})
b=pd.read_csv('../dec19/four/well_scores.csv',dtype={'id':str}).set_index('id')
rng=np.random.default_rng(20261220)
results=[]
for group in ['holdout','fresh','development']:
 s=a[a['set']==group]
 w=s.pivot_table(index='id',columns='mode',values='pq')
 density=s.groupby('id').density.mean()
 if group!='fresh':
  old=b.loc[w.index]
  print('D max difference',abs(old.D-w.D).max())
  w=w.join(old[['base_pq','A','B','C']])
 x=w.sub(w.D,axis=0)
 mask=x.H<0
 print(group,'H below D',mask.sum(),'gain above D on H losses', (x[mask]>0).sum().to_dict())
 print('H vs F: F wins',sum(x.F>x.H+1e-9),'H wins',sum(x.H>x.F+1e-9),'F rescues',sum((x.F>0)&mask))
 print('all methods on H losses',x[mask].round(6).to_string())
 for name,c in [('all',x),('dense',x[density>5]),('sparse',x[density<=5])]:
  draws=c.values[rng.integers(0,len(c),(20000,len(c)))].mean(1)
  ix=list(c.columns).index('H')
  for i,k in enumerate(c.columns):
   v=c[k].values
   diff=draws[:,i]-draws[:,ix]
   results.append([group,name,k,len(c),v.mean(),(v>1e-9).sum(),(v< -1e-9).sum(),v.min(),np.sort(v)[:-1].mean(),np.quantile(draws[:,i],.05),np.mean(diff>1e-10),np.maximum(0,diff).mean(),np.mean((c[k]-c.H).clip(lower=0))])
  if name=='all':
   for i,j in combinations(range(len(c.columns)),2):
    if 'H' not in [c.columns[i],c.columns[j]]:continue
    best=np.maximum(draws[:,i],draws[:,j])
    print(c.columns[i],c.columns[j],'mean,5th',round(best.mean(),7),round(np.quantile(best,.05),7))
t=pd.DataFrame(results,columns='set density version n mean up down worst omit_best p05 beat_H pair_gain mean_well_advantage'.split())
t.to_csv('choice.csv',index=False)
print(t[(t.density=='all')&(t['set']!='development')].round(7).to_string(index=False))
