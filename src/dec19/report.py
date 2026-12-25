"""Tabulate independent wells and separate detector checks."""
import json,csv
from pathlib import Path
import numpy as np
groups={name:json.loads(Path(name+'-dense+wide.txt').read_text()) for name in ('dev','confirm','chart','hi')}
with open('paired.csv','w',newline='') as file:
    writer=csv.writer(file)
    writer.writerow(['source','well','variant','pq','difference','pairs','missing','extra','count_ceiling','matched_ceiling'])
    for name,rows in groups.items():
        for w,r in sorted(rows.items()):
            for mode,v in r.items():
                writer.writerow([name,w,mode,v[0],v[0]-r['base'][0],*v[1:]])
print('overlap',[(k,j,len(groups[k].keys()&groups[j].keys())) for k in groups for j in groups if k<j])
if not (groups['dev'].keys()&groups['confirm'].keys()):
    groups['combined']={**groups['dev'],**groups['confirm']}
for name,rows in groups.items():
    print(name,len(rows))
    for mode in ['base','dense+wide']:
        if not all(mode in r for r in rows.values()):continue
        a=np.array([r[mode] for w,r in sorted(rows.items())])
        d=a[:,0]-np.array([r['base'][0] for w,r in sorted(rows.items())])
        ci=np.quantile(np.random.default_rng(1942).choice(d,(20000,len(d))).mean(1),[.025,.975])
        print(mode, a.mean(0).round(7).tolist(), 'mean',round(d.mean(),7),'CI',ci.round(7).tolist(),
              'wins',int((d>1e-7).sum()),'losses',int((d< -1e-7).sum()),
              'without best',round((d.sum()-d.max())/(len(d)-1),7))
