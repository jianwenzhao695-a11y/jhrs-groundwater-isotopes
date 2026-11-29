# Precipitation and groundwater isotopes across China

Analysis code for the revised manuscript *How local should precipitation isotope references be for interpreting groundwater isotopes across China?* (Journal of Hydrology: Regional Studies, EJRH-D-26-04224).

## Input files

Create an `inputs/` directory next to `run_all.py` and place the following files in it.

| File | Source and preparation |
| --- | --- |
| `Supplementary Data.xlsx` | Groundwater observations supplied as supplementary data with the manuscript. |
| `prets_cru4_10_weighted_annual_2001_2020.nc` | Annual precipitation-weighted isotope fields derived from monthly [PreTS](https://doi.org/10.1016/j.jhydrol.2025.134003) and [CRU TS v4.10](https://doi.org/10.1038/s41597-020-0453-3) over 2001–2020. Match months and grid-cell centres and calculate precipitation-weighted means for each isotope as described in Section 2.2. |
| `RCWIP2_O18_annual_0p1deg_E60E150_N0N60.tif` and `RCWIP2_H2_annual_0p1deg_E60E150_N0N60.tif` | Annual [RCWIP2](https://doi.org/10.1002/hyp.e14254) isotope fields prepared on the 0.1° analysis grid for 60–150° E and 0–60° N. Section 2.2 describes aggregation of the original 30-arc-second raster and mosaicking. The run script generates the 0.5° comparison grid. |
| `China_Province_GS20251508.shp` and `China_Province_GS20251508.prj` | China province-boundary layer used to define the study domain (map approval GS(2025)1508). Place any accompanying shapefile sidecar files in the same directory. |

## Run the analysis

```bash
conda env create -f environment.yml
conda activate jhrs-r1
python run_all.py
```

The GDAL command-line tools must be on PATH. If the GDAL Python bindings are installed in a separate environment, run `python run_all.py --gdal-python /path/to/python`.

The entry point aggregates observations, extracts precipitation isotope references, runs spatial cross-validation and common-grid comparisons, computes spatial uncertainty, and performs the sensitivity analyses. It writes predictions and analysis tables to `results/`. The southern Tibet omission test uses six coordinate–aquifer keys defined in `run_final_audits.py`.
