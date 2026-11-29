"""Prepare JHRS groundwater observations, provenance and precipitation features."""
from pathlib import Path
import argparse
import sys

import json
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "inputs"
OUT = ROOT / "results"
AUDIT = ROOT / "results"
COORD = ["longitude", "latitude"]
ISO = ["delta18O", "delta2H"]
KEY = ["hydraulic_type", *COORD]
PRETS = "prets_cru4_10_weighted_annual_2001_2020.nc"
ALBERS = "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +ellps=GRS80 +units=m +no_defs"

def project(lon, lat):
    points = "\n".join(f"{x:.12f} {y:.12f}" for x, y in zip(lon, lat))
    result = subprocess.run(
        ["gdaltransform", "-s_srs", "EPSG:4326", "-t_srs", ALBERS],
        input=points + "\n", text=True, capture_output=True, check=True,
    )
    return np.fromstring(result.stdout, sep=" ").reshape(-1, 3)[:, :2]

def extract(source, points, xy, radii):
    info = json.loads(subprocess.check_output(["gdalinfo", "-json", source], text=True))
    left, dx, rx, top, ry, dy = info["geoTransform"]
    if rx or ry or dx <= 0 or dy >= 0:
        raise ValueError(f"Unexpected grid orientation: {source}")
    width, height = info["size"]
    nodata = info["bands"][0].get("noDataValue")
    if nodata is not None:
        nodata = float(nodata)
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "grid.bin"
        subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-ot", "Float64",
                        source, str(binary)], check=True)
        values = np.fromfile(binary, dtype="<f8").reshape(height, width)
    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    height, width = values.shape
    lon, lat = points.longitude.to_numpy(), points.latitude.to_numpy()
    col = np.floor(np.round((lon - left) / dx, 10)).astype(int)
    row = np.floor(np.round((lat - top) / dy, 10)).astype(int)
    inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    local = np.full(len(points), np.nan)
    indices = np.flatnonzero(inside)
    idx = indices[valid[row[indices], col[indices]]]
    local[idx] = values[row[idx], col[idx]]
    rr, cc = np.where(valid)
    grid_lat = top + (rr + .5) * dy
    grid_lon = left + (cc + .5) * dx
    grid_values = values[rr, cc]
    weight = np.cos(np.deg2rad(grid_lat))
    tree = cKDTree(project(grid_lon, grid_lat))
    dist, nearest = tree.query(xy)
    cols = {
        "P0_cell": local,
        "P0_nearest": np.where(inside, grid_values[nearest], np.nan),
        "nearest_km": np.where(inside, dist / 1000, np.nan),
    }
    for radius in radii:
        neighborhoods = tree.query_ball_point(xy, radius * 1000)
        cols[f"Ngrid_R{radius}"] = [len(indices) for indices in neighborhoods]
        cols[f"P_R{radius}"] = [
            np.average(grid_values[indices], weights=weight[indices]) if indices else np.nan
            for indices in neighborhoods
        ]
    return pd.DataFrame(cols), [width, height, dx, abs(dy), len(rr)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdal-python", default=sys.executable, help="Python interpreter with GDAL bindings.")
    args = parser.parse_args()
    model_dir, audit_dir = OUT, AUDIT
    for folder in [model_dir, audit_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    observations = pd.read_excel(RAW / "Supplementary Data.xlsx",
                                 dtype={"sampling_date": str})
    if len(observations) != 3477:
        raise ValueError("Unexpected frozen observation count")
    observations.insert(0, "observation_id",
                        [f"SUP-{row:05d}" for row in range(2,len(observations)+2)])
    wells = observations.rename(columns={
        "longitude_deg":"longitude", "latitude_deg":"latitude",
        "aquifer_type":"hydraulic_type", "delta18O_permil":"delta18O",
        "delta2H_permil":"delta2H",
    })
    if not np.isfinite(wells[COORD+ISO].to_numpy()).all():
        raise ValueError("Incomplete coordinates or isotope pair")
    if not wells.hydraulic_type.isin(["unconfined groundwater","confined groundwater"]).all():
        raise ValueError("Unexpected aquifer category")
    points = wells.groupby(KEY, sort=True).agg(
        delta18O=("delta18O", "mean"), delta2H=("delta2H", "mean"),
        n_observations=("observation_id", "size"),
        n_source_references=("source_reference", "nunique"),
    ).reset_index()
    points.insert(0, "location_id", [f"JHRS-{i:05d}" for i in range(1, len(points) + 1)])
    link = wells[["observation_id", *KEY]].merge(points[["location_id", *KEY]], on=KEY, validate="many_to_one")
    observations = observations.merge(link[["observation_id", "location_id"]], on="observation_id", how="left", validate="one_to_one")
    xy = project(points.longitude, points.latitude)
    points[["x_m", "y_m"]] = xy
    with TemporaryDirectory() as tmp:
        pts_path = Path(tmp) / "points.csv"
        boundary_path = Path(tmp) / "distances.csv"
        points[["location_id", "x_m", "y_m"]].to_csv(pts_path, index=False)
        subprocess.run([args.gdal_python, str(Path(__file__).with_name("boundary.py")),
                       str(RAW / "China_Province_GS20251508.shp"), str(pts_path),
                       str(boundary_path), ALBERS], check=True)
        points = points.merge(pd.read_csv(boundary_path), on="location_id", validate="one_to_one")
    points["d_excess"] = points.delta2H - 8 * points.delta18O
    sources = {
        "PreTS_O18": f'NETCDF:"{(RAW / PRETS).as_posix()}":precip_delta18O_pw',
        "PreTS_H2": f'NETCDF:"{(RAW / PRETS).as_posix()}":precip_delta2H_pw',
        "RCWIP2_O18": str(RAW / "RCWIP2_O18_annual_0p1deg_E60E150_N0N60.tif"),
        "RCWIP2_H2": str(RAW / "RCWIP2_H2_annual_0p1deg_E60E150_N0N60.tif"),
    }
    # Match the complete extent, phase and resolution of the uploaded PreTS grid.
    common_dir = model_dir / "raster_sensitivity"
    common_dir.mkdir(exist_ok=True)
    template = json.loads(subprocess.check_output(["gdalinfo", "-json", sources["PreTS_O18"]], text=True))
    left, dx, _, top, _, dy = template["geoTransform"]
    width, height = template["size"]
    for label in ["RCWIP2_O18", "RCWIP2_H2"]:
        dest = common_dir / f"{label}_on_PreTS_0p5deg.tif"
        subprocess.run(["gdalwarp", "-q", "-overwrite", "-r", "average", "-te",
                        str(left), str(top + dy * height), str(left + dx * width), str(top),
                        "-ts", str(width), str(height), "-dstnodata", "nan",
                        sources[label], str(dest)], check=True)
        sources[f"{label}_matched05"] = str(dest)
    summary = []
    for name, raster in sources.items():
        features, grid = extract(raster, points, xy, [50, 100])
        points = points.join(features.add_prefix(f"{name}_"))
        summary.append({"field": name, **dict(zip(["width", "height", "dx_deg", "dy_deg", "n_valid_cells"], grid)),
                        **{f"{col}_missing": int(features[col].isna().sum()) for col in ["P0_cell", "P0_nearest", "P_R50", "P_R100"]}})
    summary = pd.DataFrame(summary)
    primary = [f"{product}_{iso}_{field}" for product in ["PreTS", "RCWIP2"]
               for iso in ["O18", "H2"] for field in ["P0_cell", "P_R50", "P_R100"]]
    sensitivity = [f"RCWIP2_{iso}_matched05_{field}" for iso in ["O18", "H2"]
                   for field in ["P0_cell", "P_R50", "P_R100"]]
    points["native_precip_complete"] = points[primary].notna().all(axis=1)
    points["matched_grid_precip_complete"] = points[sensitivity].notna().all(axis=1)
    for threshold in [200, 300]:
        interior = points.inside_study_domain & points.distance_to_boundary_km.ge(threshold)
        points[f"interior_{threshold}km"] = interior
        points[f"native_cv_{threshold}km"] = interior & points.native_precip_complete
        points[f"matched_grid_cv_{threshold}km"] = points[f"native_cv_{threshold}km"] & points.matched_grid_precip_complete
    counts = points.select_dtypes(include="bool").groupby(points.hydraulic_type).sum().reset_index()
    counts.to_csv(audit_dir / "fixed_subset_counts.csv", index=False)
    print(counts.to_string(index=False))
    points.to_csv(model_dir / "groundwater_precipitation.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(model_dir / "JHRS_model_and_provenance.xlsx", engine="openpyxl") as writer:
        sheets = {
            "Model_inputs": points, "Observation_trace": observations,
            "Raster_audit": summary, "Fixed_subset_counts": counts,
        }
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "C2"
            sheet.auto_filter.ref = sheet.dimensions
    summary.to_csv(audit_dir / "raster_coverage_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Observations: {len(observations)}; locations: {len(points)}; distinct coordinates: {len(points.drop_duplicates(COORD))}")
if __name__ == "__main__":
    main()
