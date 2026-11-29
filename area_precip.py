"""Intersect projected PreTS cells, the national mask and analysis squares."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from osgeo import ogr, gdal, osr
import numpy as np

ALBERS='+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +ellps=GRS80 +units=m +no_defs'
def rect(left,bottom,right,top):
    ring=ogr.Geometry(ogr.wkbLinearRing)
    for x,y in [(left,bottom),(right,bottom),(right,top),(left,top),(left,bottom)]:
        ring.AddPoint_2D(x,y)
    poly=ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    return poly
def projection(source):
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target=osr.SpatialReference(); target.ImportFromProj4(ALBERS)
    return osr.CoordinateTransformation(source,target)
def domain(shape):
    ds=ogr.Open(str(shape)); layer=ds.GetLayer()
    tr=projection(layer.GetSpatialRef())
    multi=ogr.Geometry(ogr.wkbMultiPolygon)
    for f in layer:
        g=f.GetGeometryRef().Clone();g.Transform(tr)
        work=[g.MakeValid()]
        while work:
            g=work.pop()
            if g.GetGeometryName()=='POLYGON': multi.AddGeometry(g)
            elif g.GetGeometryName() in {'MULTIPOLYGON','GEOMETRYCOLLECTION'}: work.extend(x.Clone() for x in g)
    return multi.UnionCascaded()
def run(raw,requests,out):
    gdal.UseExceptions()
    gdal.SetConfigOption('SHAPE_RESTORE_SHX','YES')
    from tempfile import TemporaryDirectory
    from shutil import copy2
    with TemporaryDirectory() as temp:
        shp=next(raw.glob('China_Province*.shp'))
        for p in raw.glob(shp.stem+'.*'):copy2(p,Path(temp)/p.name)
        china=domain(Path(temp)/shp.name)
    grids=defaultdict(dict)
    with requests.open() as f:
        for row in csv.DictReader(f):
            if row['isotope']!='O18':continue
            k=int(row['origin']); s=int(row['scale_km'])*1000
            gx,gy=int(row['gx']),int(row['gy'])
            l,b=float(row['left']),float(row['bottom'])
            grids[k,s][gx,gy]=(rect(l,b,l+s,b+s),l-gx*s,b-gy*s)
    tr0=osr.SpatialReference();tr0.ImportFromEPSG(4326);tr=projection(tr0)
    path=next(raw.glob('*.nc'))
    rasters=[gdal.Open(f'NETCDF:"{path.as_posix()}":precip_delta{isotope}_pw') for isotope in ['18O','2H']]
    x,dx,_,y,_,dy=rasters[0].GetGeoTransform()
    o,h=[r.ReadAsArray() for r in rasters]
    good=np.isfinite(o)&np.isfinite(h)&(o!=rasters[0].GetRasterBand(1).GetNoDataValue())&(h!=rasters[1].GetRasterBand(1).GetNoDataValue())
    accum=defaultdict(lambda:np.zeros(3))
    for i,j in zip(*np.where(good)):
        p=rect(x+j*dx,y+(i+1)*dy,x+(j+1)*dx,y+i*dy)
        p.Segmentize(.05);p.Transform(tr)
        active=[]
        minx,maxx,miny,maxy=p.GetEnvelope()
        for (k,s),index in grids.items():
            if not index: continue
            _,ox,oy=next(iter(index.values()))
            for a in range(math.floor((minx-ox)/s),math.floor((maxx-ox)/s)+1):
                for b in range(math.floor((miny-oy)/s),math.floor((maxy-oy)/s)+1):
                    if (a,b) in index:active.append((k,s,a,b,index[a,b][0]))
        if not active:continue
        p=p.Intersection(china)
        if p.IsEmpty():continue
        for k,s,a,b,q in active:
            area=p.Intersection(q).GetArea()
            accum[k,s,a,b]+=np.array([area,area*o[i,j],area*h[i,j]])
    with out.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['origin','scale_km','gx','gy','area_O18','area_H2','valid_area_fraction','valid_area_km2','domain_area_km2'])
        for (k,s),index in grids.items():
            for (a,b),(q,_,__) in index.items():
                land=china.Intersection(q).GetArea()
                area,o,h=accum[k,s,a,b]
                w.writerow([k,s//1000,a,b,o/area if area else '',h/area if area else '',area/land if land else '',area/1e6,land/1e6])
if __name__=='__main__':
    run(*(Path(arg) for arg in sys.argv[1:]))
