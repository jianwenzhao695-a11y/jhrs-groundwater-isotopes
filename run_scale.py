from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'results'
D=pd.read_csv(sys.argv[1])
SCALES=np.array([50,100,200,300,500,750,1000])
TYPES=['unconfined groundwater','confined groundwater']
SEED=20261124
BOOT=2000
xlog=np.log10(SCALES[:6]); slope_w=(xlog-xlog.mean())/sum((xlog-xlog.mean())**2)
def metrics(p,y):
    ok=np.isfinite(p)&np.isfinite(y)
    n=ok.sum(axis=-1)
    p=np.where(ok,p,np.nan);y=np.where(ok,y,np.nan)
    with np.errstate(invalid='ignore',divide='ignore'):
        p=p-np.nanmean(p,axis=-1,keepdims=True); y=y-np.nanmean(y,axis=-1,keepdims=True)
        cross=np.nansum(p*y,axis=-1); d=np.nansum(p*p,axis=-1); dy=np.nansum(y*y,axis=-1)
        return np.where(n>=4,cross/np.sqrt(d*dy),np.nan),np.where(n>=4,cross/d,np.nan)
def moments(values,g,n,base=None,nb=None):
    if base is None:
        sums=np.bincount(g,weights=values,minlength=n)
        return np.divide(sums,np.bincount(g,minlength=n),out=np.full(n,np.nan),where=np.bincount(g,minlength=n)>0)
    matrix=np.zeros((nb,n));den=matrix.copy()
    np.add.at(matrix,(base,g),values);np.add.at(den,(base,g),1)
    return matrix,den
def grids(d,scale,shift):
    xy=d[['x_m','y_m']].to_numpy()
    return np.floor((xy-shift)/(scale*1000)).astype(int)
def cells(d,scale,shift,iso):
    g=grids(d,scale,shift)
    u,inv=np.unique(g,axis=0,return_inverse=True)
    kind=d.hydraulic_type.to_numpy()
    common=np.flatnonzero(np.bincount(inv[kind==TYPES[0]],minlength=len(u))*np.bincount(inv[kind==TYPES[1]],minlength=len(u)))
    choose=np.isin(inv,common)
    d=d.loc[choose].copy()
    d['cell']=np.searchsorted(common,inv[choose])
    return d,u[common]
def variants():
    for offset,(dx,dy) in enumerate([(0,0),(.5,0),(0,.5),(.5,.5)]):
      for key in ['baseline','fixed']:
        for scale in SCALES:
          shift=np.array([dx,dy])*(50 if key=='fixed' else scale)*1000
          yield key,offset,scale,shift
def aggregate(d,loc,iso):
    pc=f'PreTS_{iso}_P0_cell'; gc='delta18O' if iso=='O18' else 'delta2H'
    n=len(loc); p=d.drop_duplicates(['cell','longitude','latitude'])
    xx=moments(p[pc],p.cell,n)
    ys=[moments(q[gc],q.cell,n) for t in TYPES for q in [d[d.hydraulic_type==t]]]
    return xx,ys
def run():
    obs=[]; boots=[]; areas=[]; requests=[]
    for iso in ['O18','H2']:
      pc=f'PreTS_{iso}_P0_cell'; gc='delta18O' if iso=='O18' else 'delta2H'
      d=D[D.inside_study_domain & D[pc].notna()].reset_index(drop=True)
      designs={}
      for size in [300,500]:
        _,g=np.unique(grids(d,size,np.zeros(2)),axis=0,return_inverse=True)
        n=g.max()+1
        w=np.random.default_rng(SEED+size).multinomial(n,np.full(n,1/n),size=BOOT)
        designs[size]=(g,n,w)
      fixed={}
      br={}
      for key,k,scale,shift in variants():
        if key=='fixed' and scale==50: fixed[k]=cells(d,50,shift,iso)[0].index
        source=d if key=='baseline' else d.loc[fixed[k]]
        a,loc=cells(source,scale,shift,iso)
        p,y=aggregate(a,loc,iso)
        for it,t in enumerate(TYPES):
          r,b=metrics(p,y[it])
          obs.append([iso,key,k,scale,t,len(loc),(a.hydraulic_type==t).sum(),r,b])
        if key=='baseline':
          for i,(gx,gy) in enumerate(loc):
            requests.append([iso,k,scale,gx,gy,*((loc[i]*scale*1000)+shift),p[i],y[0][i],y[1][i]])
        if scale==1000: continue
        ncell=len(loc)
        pdedup=a.drop_duplicates(['cell','longitude','latitude'])
        for size,(g,nb,w) in designs.items():
          mat=[]
          for q,col in [(pdedup,pc),*( (a[a.hydraulic_type==t],gc) for t in TYPES)]:
            sm,ct=moments(q[col].to_numpy(),q.cell.to_numpy(),ncell,g[q.index],nb)
            denom=w@ct
            weighted=w@sm
            mat.append(np.divide(weighted,denom,out=np.full_like(weighted,np.nan),where=denom>0))
          for i,t in enumerate(TYPES):
            ok=np.isfinite(mat[1])&np.isfinite(mat[2])
            br[key,size,k,scale,t]=metrics(np.where(ok,mat[0],np.nan),mat[i+1])
      for key in ['baseline','fixed']:
        for size,(_,nb,w) in designs.items():
          for t in TYPES:
            rr=np.array([[br[key,size,k,s,t][0] for s in SCALES[:6]] for k in range(4)])
            bb=np.array([[br[key,size,k,s,t][1] for s in SCALES[:6]] for k in range(4)])
            for name,values in [('fisher_z_r',np.mean(np.arctanh(np.clip(rr,-.99999999,.99999999)),axis=0)),('beta',np.median(bb,axis=0))]:
              trend=slope_w@values; valid=trend[np.isfinite(trend)]
              if len(valid):
                boots.append([iso,key,size,t,name,nb,len(valid),*np.quantile(valid,[.025,.5,.975])])
      for n,(dx,dy) in enumerate(np.random.default_rng(SEED).random((100,2))):
        for scale in SCALES[:6]:
          a,loc=cells(d,scale,np.array([dx,dy])*scale*1000,iso)
          p,y=aggregate(a,loc,iso)
          for i,t in enumerate(TYPES):
            r,b=metrics(p,y[i])
            obs.append([iso,'random',n,scale,t,len(loc),(a.hydraulic_type==t).sum(),r,b])
      print(iso,flush=True)
    pd.DataFrame(obs,columns=['isotope','design','origin','scale_km','aquifer','n_cells','n_locations','r','beta']).to_csv(OUT/'scale_curves.csv',index=False)
    pd.DataFrame(boots,columns=['isotope','design','bootstrap_block_km','aquifer','measure','n_blocks','n_valid','lower','median','upper']).to_csv(OUT/'scale_joint_bootstrap.csv',index=False)
    pd.DataFrame(requests,columns=['isotope','origin','scale_km','gx','gy','left','bottom','precip_at_locations','unconfined','confined']).to_csv(OUT/'scale_cell_requests.csv',index=False)
if __name__=='__main__':run()
