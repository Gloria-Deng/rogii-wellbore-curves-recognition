"""Analyze a fixed candidate by ground-truth curve count, averaging over wells."""
import csv
import numpy as np
from pathlib import Path
with open('paired.csv') as f:
    rows=[r for r in csv.DictReader(f) if r['source'] in ('dev','confirm') and r['variant']=='dense+wide']
g=np.array([float(r['pairs'])+float(r['missing']) for r in rows])
delta=np.array([float(r['difference']) for r in rows])
pq=np.array([float(r['pq']) for r in rows])
ceiling=np.array([float(r['count_ceiling']) for r in rows])
paired=np.array([float(r['matched_ceiling']) for r in rows])
with Path('complexity.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['mean_annotations_per_window','wells','improved','lower','mean_delta','pq','count_loss','matching_loss','geometry_loss'])
    for label,keep in [('up to 2',g<=2),('over 2 to 5',(g>2)&(g<=5)),('over 5',g>5),('all',g>0)]:
        d=delta[keep]
        values=[label,len(d),sum(d>1e-7),sum(d< -1e-7)]
        for a in [delta,pq,1-ceiling,ceiling-paired,paired-pq]:
            values.append(round(a[keep].mean(),7))
        print(values)
        out.writerow(values)
