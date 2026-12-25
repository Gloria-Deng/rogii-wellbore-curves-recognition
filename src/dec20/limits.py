from final_eval import *
def limits(p):
    d=pickle.load(p.open('rb'));w=p.stem
    pairs=[('old','m6'),('m6','old')] if p.parent.name=='validation' else [('forward','reverse'),('reverse','forward'),('fused','reverse')]
    group='holdout' if p.parent.name=='validation' else 'fresh'
    if group=='holdout':
        for kind in ['t60g600','t75g1600']:
            d[kind]=clean(Path('extra24-predict/preds',kind+'_'+w+'.json').read_bytes(),w)
            pairs.append((kind,'m6'))
    rows=[]
    for k,q in pairs:
        c=d[k];h=suggest(c,d[q])
        for label,m in [('D','D'),('H',policies['H']),('F',policies['F']),('H_no_add','wide+multi+edge'),('H_no_join','votes+multi+edge'),('H_position','multi+edge')]:
            z,(j,a,n)=revise(c,m,h)
            pq,tp,fn,fp=np.asarray(metric._native_windows(d['gt'],z,d['zone'],1600)[0]).T
            den=2*tp+fn+fp
            pos=2*tp/den
            count=2*np.minimum(tp+fn,tp+fp)/den
            rows.append([w,group,k,label,len(pq),np.mean(tp+fn),np.mean(pq),np.mean(pos),np.mean(count),np.mean(1-count),np.mean(count-pos),np.mean(pos-pq),np.mean(abs(fn-fp))])
    return rows
if __name__=='__main__':
    paths=[p for p in Path('validation').glob('*.pkl') if fold.get(p.stem)=='holdout']+list(Path('fresh').glob('*.pkl'))
    with Pool(8) as pool:
        d=pd.DataFrame([r for rows in pool.imap_unordered(limits,sorted(paths,key=lambda p:-p.stat().st_size)) for r in rows],columns='id set model version windows density pq pair_max count_max count_loss pair_loss position_loss mae'.split())
    d.to_csv('limits_by_well.csv',index=False)
    d=d.groupby(['id','set','version'],as_index=False).mean(numeric_only=True)
    out=[]
    for label,s in [('all',d),('dense',d[d.density>5])]:
        a=s.groupby(['set','version']).mean(numeric_only=True).reset_index()
        a['group']=label
        out.append(a)
    b=pd.concat(out);b.to_csv('limits.csv',index=False)
    print(b.round(7).to_string(index=False))
