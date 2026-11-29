"""Finish the paired raster and coarse-cell sensitivity analyses."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
MODEL = Path(sys.argv[1]).resolve()
PRIOR = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(PRIOR))
import run_scale as scale

MAIN = PRIOR / 'results'
identity = ['longitude','latitude','hydraulic_type']
# Coordinate–aquifer keys of the six groups used in the omission sensitivity.
tibet = pd.DataFrame([
    (90.48, 30.08, 'confined groundwater'),
    (91.13, 28.80, 'unconfined groundwater'),
    (91.45, 28.96, 'unconfined groundwater'),
    (91.66, 29.00, 'unconfined groundwater'),
    (91.90, 28.83, 'unconfined groundwater'),
    (91.92, 28.80, 'unconfined groundwater'),
], columns=identity)
IDS = set(scale.D.merge(tibet, on=identity, validate='one_to_one').location_id)
assert len(IDS) == 6
ISOTOPES = ['O18', 'H2']
KEY = ['subset_km','degree','repeat','fold','location_id']

def paired_raster():
    obs = pd.read_csv(MAIN/'oof_predictions.csv.gz')
    obs = obs.query('isotope=="O18" and ((product=="RCWIP2" and design in ["main","grid05","nearest"]) or (product=="PreTS" and design in ["main","nearest"]))')
    model = pd.read_csv(MODEL).set_index('location_id')
    rows = []
    for product, design in [('RCWIP2','grid05'),('RCWIP2','nearest'),('PreTS','nearest')]:
        x = obs[obs['product'].eq(product)]
        paired = x[x.design.eq('main')].merge(x[x.design.eq(design)],on=KEY,suffixes=('_base','_alt'),validate='one_to_one')
        assert len(paired) == sum(x.design.eq(design))
        assert np.array_equal(paired.observed_base,paired.observed_alt)
        for (sub,degree), q in paired.groupby(['subset_km','degree']):
            q = q.sort_values(['repeat','location_id'])
            ids = q.loc[q.repeat.eq(q.repeat.min()),'location_id']
            y = q.observed_base.to_numpy().reshape(20,-1)[0]
            xy = model.loc[ids,['x_m','y_m']].to_numpy()
            sst = np.sum((y-y.mean())**2)
            n = len(y)
            def error(field):
                return (q[field].to_numpy().reshape(20,n)-y)**2
            local = error('local_base')-error('local_alt')
            base_local = error('local_base'); alt_local = error('local_alt')
            for radius in ['R50','R100']:
                base_reg = error(radius+'_base'); alt_reg = error(radius+'_alt')
                regional = base_reg-alt_reg
                delta = regional-local
                row = {'product':product,'design':design,'subset_km':sub,'degree':degree,'model':radius,'n':n}
                for label,v in [('local_R2_change',local),('regional_R2_change',regional),('gain_R2_change',delta)]:
                    by_repeat = v.sum(1)/sst
                    row[label] = np.median(by_repeat)
                    for size in [300,500]:
                        _,g = np.unique(np.floor(xy/(size*1000)),axis=0,return_inverse=True)
                        A = np.eye(g.max()+1)[g]
                        w = np.random.default_rng(20261124 if size==300 else 20261624).multinomial(A.shape[1],np.ones(A.shape[1])/A.shape[1],size=2000)
                        sw = w@A.sum(0)
                        den = w@(A.T@(y*y))-(w@(A.T@y))**2/sw
                        boot = np.median((w@(A.T@v.T))/den[:,None],axis=1)
                        row[f'{label}_lo_{size}'],row[f'{label}_hi_{size}'] = np.quantile(boot,[.025,.975])
                rm = lambda e: np.sqrt(e.mean(1))
                row['local_RMSE_change'] = np.median(rm(alt_local)-rm(base_local))
                row['regional_RMSE_change'] = np.median(rm(alt_reg)-rm(base_reg))
                row['gain_RMSE_change'] = np.median((rm(alt_local)-rm(alt_reg))-(rm(base_local)-rm(base_reg)))
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'paired_raster_decomposition.csv',index=False)

def calculate(d,iso):
    results=[]
    for _,k,width,shift in (v for v in scale.variants() if v[0]=='baseline' and v[2]<1000):
        z,c = scale.cells(d,width,shift,iso)
        x,y = scale.aggregate(z,c,iso)
        for j,ty in enumerate(scale.TYPES):
            r,b = scale.metrics(x,y[j])
            results.append([k,width,ty,len(c),float(r),float(b)])
    raw = pd.DataFrame(results,columns=['origin','scale_km','aquifer','n_cells','r','beta'])
    raw['z'] = np.arctanh(raw.r)
    mean = raw.groupby(['aquifer','scale_km']).agg(z=('z','mean'),beta=('beta','median')).reset_index()
    slopes = {}
    for typ,g in mean.groupby('aquifer'):
        slopes[typ] = (scale.slope_w@g.z,scale.slope_w@g.beta)
    return raw,slopes

def coarse_audits():
    coverage=[]; omits=[]; special=[]
    for iso in ISOTOPES:
        d=scale.D[scale.D.inside_study_domain & scale.D[f'PreTS_{iso}_P0_cell'].notna()].reset_index(drop=True)
        z,c=scale.cells(d,750,np.zeros(2),iso)
        raw,base=calculate(d,iso)
        special.append(raw.assign(isotope=iso,scenario='full'))
        for cell,group in z.groupby('cell'):
            ids=set(group.location_id)
            raw,slopes=calculate(d[~d.location_id.isin(ids)],iso)
            for typ in scale.TYPES:
                rr,bb=slopes[typ]
                omits.append([iso,int(c[cell,0]),int(c[cell,1]),len(ids),group.longitude.mean(),group.latitude.mean(),ids==IDS,typ,rr,bb,base[typ][0]-rr,base[typ][1]-bb])
            if ids==IDS:
                special.append(raw.assign(isotope=iso,scenario='omit_south_tibet'))
        for k,shift in enumerate(np.array([(0,0),(25000,0),(0,25000),(25000,25000)])):
            fixed=d.loc[scale.cells(d,50,shift,iso)[0].index]
            for width in scale.SCALES[:6]:
                a,ac=scale.cells(d,width,shift,iso)
                b,bc=scale.cells(fixed,width,shift,iso)
                mask=pd.MultiIndex.from_arrays(ac.T).isin(pd.MultiIndex.from_arrays(bc.T))
                assert mask.sum()==len(bc)
                p,y=scale.aggregate(a,ac,iso)
                q,v=scale.aggregate(b,bc,iso)
                for j,typ in enumerate(scale.TYPES):
                    for name,x,t in [('full_extent',p,y[j]),('same_extent_all_points',p[mask],y[j][mask]),('same_extent_fixed_points',q,v[j])]:
                        r,beta=scale.metrics(x,t)
                        coverage.append([iso,k,width,typ,name,len(x),float(r),float(beta)])
    pd.DataFrame(coverage,columns=['isotope','origin','scale_km','aquifer','scenario','n_cells','r','beta']).to_csv(OUT/'coverage_decomposition.csv',index=False)
    o=pd.DataFrame(omits,columns=['isotope','grid_x','grid_y','n_omitted','mean_lon','mean_lat','south_tibet','aquifer','z_trend','beta_trend','z_trend_reduction','beta_trend_reduction'])
    o['z_influence_rank']=o.groupby(['isotope','aquifer']).z_trend_reduction.rank(ascending=False,method='min')
    assert o.groupby(['isotope','aquifer']).size().eq(20).all()
    assert o.loc[o.south_tibet,'z_influence_rank'].eq(1).all()
    o.to_csv(OUT/'all_20_coarse_cell_omissions.csv',index=False)
    pd.concat(special).to_csv(OUT/'south_tibet_full_curves.csv',index=False)

def omitted_bootstrap():
    original=scale.D
    scale.D=original[~original.location_id.isin(IDS)].reset_index(drop=True)
    scale.OUT=OUT/'without_south_tibet'
    scale.OUT.mkdir(exist_ok=True)
    try:
        scale.run()
    finally:
        scale.D=original

def cross_design():
    x=pd.read_csv(MAIN/'cv_performance.csv').query('isotope=="O18" and model in ["R50","R100"]').copy()
    x['positive_median']=x.delta_R2.gt(0)
    x['positive_300_interval']=x.delta_R2_lo_300.gt(0)
    x['positive_500_interval']=x.delta_R2_lo_500.gt(0)
    x['both_intervals']=x.positive_300_interval & x.positive_500_interval
    x.groupby('design').agg(n=('model','size'),positive=('positive_median','sum'),positive_300_interval=('positive_300_interval','sum'),positive_500_interval=('positive_500_interval','sum'),both_intervals=('both_intervals','sum'),min_gain=('delta_R2','min'),max_gain=('delta_R2','max')).to_csv(OUT/'cv_robustness_summary.csv')
    x[x.both_intervals].to_csv(OUT/'cv_positive_at_both_block_sizes.csv',index=False)

if __name__=='__main__':
    paired_raster()
    cross_design()
    coarse_audits()
    omitted_bootstrap()
