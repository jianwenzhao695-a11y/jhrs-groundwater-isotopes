from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent/'results'
D=pd.read_csv(sys.argv[1])
s=pd.read_csv(OUT/'scale_curves.csv')
a=pd.read_csv(OUT/'scale_area_precip.csv')
q=pd.read_csv(OUT/'scale_cell_requests.csv').merge(a,on=['origin','scale_km','gx','gy'],how='left',validate='many_to_one')
fields=[]
for (iso,origin,scale),d in q.groupby(['isotope','origin','scale_km']):
    f=d.dropna(subset=[f'area_{iso}'])
    for aq in ['unconfined','confined']:
        for ref,col in [('well_coordinates','precip_at_locations'),('cell_area',f'area_{iso}')]:
            r=f[col].corr(f[aq]); beta=np.polyfit(f[col],f[aq],1)[0]
            fields.append([iso,origin,scale,aq,ref,len(d),len(f),r,beta,f.valid_area_fraction.median(),f.valid_area_fraction.min()])
area=pd.DataFrame(fields,columns=['isotope','origin','scale_km','aquifer','reference','n_original_cells','n_paired_cells','r','beta','median_valid_area_fraction','minimum_valid_area_fraction'])
area.to_csv(OUT/'scale_area_comparison.csv',index=False)
samples=[]
for iso in ['O18','H2']:
  d=D[D.inside_study_domain & D[f'PreTS_{iso}_P0_cell'].notna()].copy()
  for k,shift in enumerate([(0,0),(25000,0),(0,25000),(25000,25000)]):
    d['gx'],d['gy']=np.floor((d[['x_m','y_m']].to_numpy()-shift)/50000).astype(int).T
    shared=d.groupby(['gx','gy']).hydraulic_type.transform('nunique').eq(2)
    samples.append(d.loc[shared,['location_id','hydraulic_type','longitude','latitude','gx','gy']].assign(isotope=iso,origin=k))
pd.concat(samples).to_csv(OUT/'fixed_scale_membership.csv',index=False)

w=pd.read_csv(OUT/'well_consensus.csv')
audits=[]
for sub in [200,300]:
    d=w.query('subset_km==@sub and design=="main"').merge(D,on='location_id')
    xy=d[['x_m','y_m']].to_numpy()
    tree=cKDTree(xy); ds=tree.query(xy,k=9)[0][:,1:]/1000
    d['nearest_well_km']=ds[:,0]; d['mean_8_well_km']=ds.mean(1)
    d['wells_within_100km']=tree.query_ball_point(xy,100000,return_length=True)-1
    p0=d.PreTS_O18_P0_cell; r0=d.RCWIP2_O18_P0_cell
    p1=d.PreTS_O18_P_R100; r1=d.RCWIP2_O18_P_R100
    fields={'nearest_well_km':d.nearest_well_km,'mean_8_well_km':d.mean_8_well_km,'wells_within_100km':d.wells_within_100km,
            'local_product_difference':abs(p0-r0),'regional_product_difference':abs(p1-r1),
            'shift_product_difference':abs((p1-p0)-(r1-r0))}
    _,g=np.unique(np.floor(xy/300000),axis=0,return_inverse=True)
    groups=[np.flatnonzero(g==j) for j in range(g.max()+1)]
    draws=np.random.default_rng(20261124+sub).integers(len(groups),size=(1000,len(groups)))
    ix=[np.concatenate([groups[k] for k in z]) for z in draws]
    for label,v in fields.items():
        x=v.to_numpy(); y=d.consensus.to_numpy()
        b=[spearmanr(x[i],y[i]).statistic for i in ix]
        audits.append([sub,label,len(d),len(groups),spearmanr(x,y).statistic,*np.nanquantile(b,[.025,.975])])
pd.DataFrame(audits,columns=['subset_km','diagnostic','n','n_blocks','rho','lower','upper']).to_csv(OUT/'consensus_covariate_audit.csv',index=False)

