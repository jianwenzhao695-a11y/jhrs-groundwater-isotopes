from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent/'results'
P=Path(sys.argv[1])
D=pd.read_csv(P)
D=D[D.hydraulic_type.eq('unconfined groundwater')].reset_index(drop=True)
SEED=20261124
REPS=20
BOOT=2000
MODELS=['trend','local','R50','R100']
OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(SEED)
def blocks(xy,size):
    return np.unique(np.floor(xy/(size*1000)).astype(int),axis=0,return_inverse=True)[1]
def fits(x,t,y,prec,degree):
    mean=x.mean(0); sd=x.std(0); sd[sd==0]=1
    def basis(x):
        a,b=((x-mean)/sd).T
        v=[np.ones(len(a)),a,b]
        if degree==2: v += [a*a,a*b,b*b]
        return np.stack(v,axis=1)
    a,b=basis(x),basis(t)
    out=[]
    for j in range(4):
        aa,bb=a,b
        if j:
            m=prec[0][:,j-1].mean(); s=prec[0][:,j-1].std() or 1
            aa=np.column_stack((a,(prec[0][:,j-1]-m)/s))
            bb=np.column_stack((b,(prec[1][:,j-1]-m)/s))
        coef,_,rank,_=np.linalg.lstsq(aa,y,rcond=None)
        if rank<aa.shape[1]: raise ValueError('rank-deficient model')
        out.append(bb@coef)
    return np.stack(out,axis=1)
def interval(y,pred,xy):
    err=(pred-y[None,:,None])**2
    data={}
    for size in [300,500]:
        g=blocks(xy,size); n=g.max()+1
        weights=np.random.default_rng(SEED+size+len(y)).multinomial(n,np.full(n,1/n),size=BOOT)
        A=np.eye(n)[g]
        nobs=weights@A.sum(0)
        sy=weights@(A.T@y); sy2=weights@(A.T@(y*y)); sst=sy2-sy*sy/nobs
        agg=np.einsum('rnm,ng->grm',err,A).reshape(n,-1)
        se=(weights@agg).reshape(BOOT,REPS,4)
        r2=1-se/sst[:,None,None]; rm=np.sqrt(se/nobs[:,None,None])
        data[size]=(n,np.median(r2,axis=1),np.median(rm,axis=1),
                    np.median(r2-r2[:,:,1:2],axis=1),np.median(rm[:,:,1:2]-rm,axis=1))
    return data
def cv():
    rows=[]; record=[]; diagnostics=[]; vari=[]; distances=[]; foldrows=[]; gains=[]
    for sub in [200,300]:
      d=D[D[f'native_cv_{sub}km']].reset_index(drop=True)
      xy=d[['x_m','y_m']].to_numpy()
      configs=[('main',300,50),('buffer100',300,100),('buffer150',300,150),('block500',500,50),('grid05',300,50),('nearest',300,50)]
      for config,block,buffer in configs:
        gr=blocks(xy,block); plans=[]
        for rep in range(REPS):
          order=np.random.default_rng(SEED+sub*1000+block+rep).permutation(gr.max()+1)
          lut=np.empty(len(order),int);lut[order]=np.arange(len(order))%5
          folds=lut[gr]; spl=[]
          for f in range(5):
            te=np.flatnonzero(folds==f); cand=np.flatnonzero(folds!=f)
            keep=cKDTree(xy[te]).query(xy[cand])[0]>buffer*1000
            tr=cand[keep]
            dd=cKDTree(xy[tr]).query(xy[te])[0]/1000
            assert dd.min()>buffer
            spl.append((tr,te,dd))
            if config not in ['grid05','nearest']:
             diagnostics.append([sub,config,rep,f,len(te),len(cand),len(tr),*np.quantile(dd,[0,.25,.5,.75,1])])
             distances.extend((sub,config,rep,f,d.location_id.iloc[i],v) for i,v in zip(te,dd))
          plans.append(spl)
        for iso in (['O18','H2'] if config=='main' else ['O18']):
          y=d['delta18O' if iso=='O18' else 'delta2H'].to_numpy()
          for prod in (['RCWIP2'] if config=='grid05' else ['PreTS','RCWIP2']):
            field=f'{prod}_{iso}'+('_matched05' if config=='grid05' else '')
            pp=d[[f'{field}_P0_{"nearest" if config=="nearest" else "cell"}',f'{field}_P_R50',f'{field}_P_R100']].to_numpy()
            assert np.isfinite(pp).all()
            for degree in [1,2]:
              pred=np.full((REPS,len(d),4),np.nan)
              for rep,spl in enumerate(plans):
                for f,(tr,te,dd) in enumerate(spl):
                  pred[rep,te,:]=fits(xy[tr],xy[te],y[tr],(pp[tr],pp[te]),degree)
                  if config=='main' or iso=='O18':
                    record.extend(zip([sub]*len(te),[config]*len(te),[prod]*len(te),[iso]*len(te),[degree]*len(te),[rep]*len(te),[f]*len(te),d.location_id.iloc[te],y[te],dd,*pred[rep,te,:].T))
              assert np.isfinite(pred).all()
              e=(pred-y[None,:,None])**2
              r2=1-e.sum(1)/sum((y-y.mean())**2)
              rm=np.sqrt(e.mean(1))
              unc=interval(y,pred,xy)
              for j,m in enumerate(MODELS):
                dr=r2[:,j]-r2[:,1]; dm=rm[:,1]-rm[:,j]
                row=dict(subset_km=sub,design=config,product=prod,isotope=iso,degree=degree,model=m,n=len(y),
                         R2=np.median(r2[:,j]),RMSE=np.median(rm[:,j]),delta_R2=np.median(dr),delta_RMSE=np.median(dm),
                         positive_fraction=(dr>0).mean(),repeat_delta_min=dr.min(),repeat_delta_max=dr.max())
                for size,(n,*arrays) in unc.items():
                  row[f'n_blocks_{size}']=n
                  for key,a in zip(['R2','RMSE','delta_R2','delta_RMSE'],arrays):
                   row[f'{key}_lo_{size}'],row[f'{key}_hi_{size}']=np.quantile(a[:,j],[.025,.975])
                rows.append(row)
                if config in ('main','buffer100','buffer150') and iso=='O18':
                  dist=pdist(xy)/1000
                  for low,high in zip([0,25,50,75,100,150,200,300,500,750],[25,50,75,100,150,200,300,500,750,1000]):
                    ok=(dist>=low)&(dist<high)
                    if not ok.any(): continue
                    gammas=[.5*pdist((y-pred[k,:,j])[:,None],metric='sqeuclidean')[ok].mean() for k in range(REPS)]
                    var=np.var(y[None,:]-pred[:,:,j],axis=1,ddof=1)
                    ratios=np.array(gammas)/var
                    vari.append([sub,config,prod,degree,m,low,high,ok.sum(),np.median(gammas),np.median(ratios),*np.quantile(ratios,[.1,.9])])
              if iso=='O18' and config in ('main','buffer100','buffer150'):
                gain=np.median(e[:,:,1]-e[:,:,3],axis=0)
                gains.extend(zip([sub]*len(d),[config]*len(d),[prod]*len(d),[degree]*len(d),d.location_id,gain))
        print(sub,config,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'cv_performance.csv',index=False)
    pd.DataFrame(record,columns=['subset_km','design','product','isotope','degree','repeat','fold','location_id','observed','train_distance_km',*MODELS]).to_csv(OUT/'oof_predictions.csv.gz',index=False,compression='gzip')
    pd.DataFrame(diagnostics,columns=['subset_km','design','repeat','fold','n_test','n_train_before','n_train','distance_min','distance_q25','distance_median','distance_q75','distance_max']).to_csv(OUT/'fold_diagnostics.csv',index=False)
    pd.DataFrame(distances,columns=['subset_km','design','repeat','fold','location_id','train_distance_km']).to_csv(OUT/'validation_distances.csv.gz',index=False)
    pd.DataFrame(vari,columns=['subset_km','design','product','degree','model','lag_lo_km','lag_hi_km','n_pairs','semivariance','semivariance_over_variance','ratio_p10','ratio_p90']).to_csv(OUT/'residual_variograms.csv',index=False)
    g=pd.DataFrame(gains,columns=['subset_km','design','product','degree','location_id','error_gain'])
    g['percentile']=g.groupby(['subset_km','design','product','degree']).error_gain.rank(pct=True)
    z=g.groupby(['subset_km','design','location_id']).agg(consensus=('percentile','mean'),positive_models=('error_gain',lambda x:(x>0).sum())).reset_index()
    z.to_csv(OUT/'well_consensus.csv',index=False)
    p=z.pivot(index='location_id',columns=['subset_km','design'],values='consensus')
    p.corr(method='spearman').to_csv(OUT/'consensus_spearman.csv')
if __name__=='__main__': cv()
