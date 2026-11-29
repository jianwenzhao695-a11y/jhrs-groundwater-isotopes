"""Rebuild the shapefile index on a copy and calculate interior distances."""
import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from osgeo import gdal, ogr, osr

def main(shape, points_file, output, albers):
    gdal.UseExceptions()
    with TemporaryDirectory() as tmp:
        copy = Path(tmp) / Path(shape).name
        for sidecar in Path(shape).parent.glob(Path(shape).stem + ".*"):
            shutil.copy2(sidecar, Path(tmp) / sidecar.name)
        gdal.SetConfigOption("SHAPE_RESTORE_SHX", "YES")
        dataset = ogr.Open(str(copy))
        layer = dataset.GetLayer()
        source = layer.GetSpatialRef()
        assumption = source is None
        if assumption:
            source = osr.SpatialReference()
            source.ImportFromEPSG(4326)
        source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target = osr.SpatialReference()
        target.ImportFromProj4(albers)
        transform = osr.CoordinateTransformation(source, target)
        multi = ogr.Geometry(ogr.wkbMultiPolygon)
        feature_count = layer.GetFeatureCount()
        for feature in layer:
            geo = feature.GetGeometryRef().Clone()
            geo.Transform(transform)
            stack = [geo.MakeValid()]
            while stack:
                geom = stack.pop()
                if geom.GetGeometryName() == "POLYGON":
                    multi.AddGeometry(geom)
                elif geom.GetGeometryName() in {"MULTIPOLYGON", "GEOMETRYCOLLECTION"}:
                    stack.extend(part.Clone() for part in geom)
        dissolved = multi.UnionCascaded()
        if dissolved is None or dissolved.IsEmpty():
            raise RuntimeError("Province union is empty")
        edges = dissolved.Boundary()
        with open(points_file, newline="") as src, open(output, "w", newline="") as dst:
            writer = csv.writer(dst)
            writer.writerow(["location_id", "inside_study_domain", "distance_to_boundary_km"])
            for row in csv.DictReader(src):
                pt = ogr.Geometry(ogr.wkbPoint)
                pt.AddPoint_2D(float(row["x_m"]), float(row["y_m"]))
                writer.writerow([row["location_id"], bool(dissolved.Intersects(pt)), edges.Distance(pt) / 1000])
        print(f"Boundary features={feature_count}; assumed EPSG:4326={assumption}")

if __name__ == "__main__":
    main(*sys.argv[1:])
