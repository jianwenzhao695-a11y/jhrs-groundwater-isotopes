"""Test incremental regional precipitation information using the original CV folds."""
import sys
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

out=Path(__file__).resolve().parent/'results'
spec=importlib.util.spec_from_file_location('original_cv',Path(sys.argv[2])/'run_cv.py')
cv=importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
prior=Path(sys.argv[2])/'results'
obs=pd.read_csv(prior/'oof_predictions.csv.gz').query('isotope=="O18" and design in ["main","buffer100"]')
rows=[]; records=[]
for (sub,design,prod,degree),q in obs.groupby(['subset_km','design','product','degree']):
    ids=sorted(q.location_id.unique())
    d=cv.D.set_index('location_id').loc[ids]
    xy=d[['x_m','y_m']].to_numpy()
    y=d.delta18O.to_numpy()
    p=d[[f'{prod}_O18_P0_cell',f'{prod}_O18_P_R50',f'{prod}_O18_P_R100']].to_numpy()
    gr=cv.blocks(xy,300)
    dist=50 if design=='main' else 100
    for j,radius in enumerate(['R50','R100'],1):
        predictions=np.full((cv.REPS,len(d),4),np.nan)
        conditioning=[]; correlation=[]
        for rep,v in q.groupby('repeat'):
            v=v.set_index('location_id').loc[ids]
            assert np.allclose(v.observed,y)
            folds=v.fold.to_numpy()
            order=np.random.default_rng(cv.SEED+sub*1000+300+rep).permutation(gr.max()+1)
            lut=np.empty(len(order),int); lut[order]=np.arange(len(order))%5
            assert np.array_equal(folds,lut[gr])
            predictions[rep,:,:3]=v[['trend','local',radius]]
            for fold in range(5):
                te=np.flatnonzero(folds==fold); cand=np.flatnonzero(folds!=fold)
                tr=cand[cKDTree(xy[te]).query(xy[cand])[0]>dist*1000]
                actual=cKDTree(xy[tr]).query(xy[te])[0]/1000
                assert np.allclose(actual,v.train_distance_km.to_numpy()[te])
                orig=cv.fits(xy[tr],xy[te],y[tr],(p[tr],p[te]),degree)
                assert np.allclose(orig[:,1],predictions[rep,te,1])
                assert np.allclose(orig[:,j+1],predictions[rep,te,2])
                feat=np.column_stack((xy,p[:,0],p[:,j]-p[:,0]))
                a=(feat-feat[tr].mean(0))/feat[tr].std(0)
                x,z,local,diff=a.T
                cols=[np.ones(len(d)),x,z]
                if degree==2: cols.extend([x*x,x*z,z*z])
                X=np.column_stack([*cols,local,diff])
                coef,_,rank,_=np.linalg.lstsq(X[tr],y[tr],rcond=None)
                assert rank==X.shape[1]
                conditioning.append(np.linalg.cond(X[tr]))
                correlation.append(np.corrcoef(local[tr],diff[tr])[0,1])
                predictions[rep,te,3]=X[te]@coef
            records.extend(zip([sub]*len(d),[design]*len(d),[prod]*len(d),[degree]*len(d),[radius]*len(d),[rep]*len(d),folds,ids,y,*predictions[rep].T))
        assert np.isfinite(predictions).all()
        e=(predictions-y[None,:,None])**2
        r2=1-e.sum(1)/sum((y-y.mean())**2)
        rmse=np.sqrt(e.mean(1))
        gb={}
        for size in [300,500]:
            group=cv.blocks(xy,size)
            n=group.max()+1
            weights=np.random.default_rng(cv.SEED+size+len(y)).multinomial(n,np.full(n,1/n),size=cv.BOOT)
            A=np.eye(n)[group]
            nobs=weights@A.sum(0)
            sy=weights@(A.T@y)
            sst=weights@(A.T@(y*y))-sy*sy/nobs
            se=(weights@np.einsum('rnm,ng->grm',e,A).reshape(n,-1)).reshape(cv.BOOT,cv.REPS,4)
            gb[size]=(n,1-se/sst[:,None,None],np.sqrt(se/nobs[:,None,None]))
        for base,label in [(1,'local'),(2,'regional')]:
            gain=r2[:,3]-r2[:,base]
            rmse_gain=rmse[:,base]-rmse[:,3]
            row=dict(subset_km=sub,design=design,product=prod,degree=degree,radius=radius,reference=label,n=len(d),combined_R2=np.median(r2[:,3]),combined_RMSE=np.median(rmse[:,3]),reference_R2=np.median(r2[:,base]),reference_RMSE=np.median(rmse[:,base]),delta_R2=np.median(gain),delta_RMSE=np.median(rmse_gain),positive_repeat_fraction=np.mean(gain>0),median_P0_D_correlation=np.median(correlation),max_design_condition=np.max(conditioning))
            for size,(n,rb,mb) in gb.items():
                row[f'n_blocks_{size}']=n
                for field,g in [('delta_R2',rb[:,:,3]-rb[:,:,base]),('delta_RMSE',mb[:,:,base]-mb[:,:,3])]:
                    row[f'{field}_lo_{size}'],row[f'{field}_hi_{size}']=np.quantile(np.median(g,axis=1),[.025,.975])
            rows.append(row)
res=pd.DataFrame(rows)
assert len(res)==64
res.to_csv(out/'incremental_performance.csv',index=False)
oof=pd.DataFrame(records,columns=['subset_km','design','product','degree','radius','repeat','fold','location_id','observed','trend','local','regional','combined'])
assert not oof.duplicated(['subset_km','design','product','degree','radius','repeat','location_id']).any()
oof.to_csv(out/'incremental_oof.csv.gz',index=False)
for k,a in res.groupby(['design','radius','reference']):
    print(k,'positive',sum(a.delta_R2>0),'both',sum(a.delta_R2_lo_300.gt(0)&a.delta_R2_lo_500.gt(0)),'range',a.delta_R2.min(),a.delta_R2.max())
