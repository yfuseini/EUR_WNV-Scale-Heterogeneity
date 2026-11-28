import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray
from shapely.geometry import mapping
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=UserWarning, message="Pandas requires version")

# ═══════════════════════════════════════════════════════════════════════════
#  NUTS3 ZONAL-STATS EXTRACTION FOR PER-PIXEL ANNUAL BIOCLIM
#  ---------------------------------------------------------------------
#  Same zonal-stats pattern as the monthly-weather NUTS3 extraction script
#  (extract_nuts3_worker / spatial_stats / run_extraction), just pointed at
#  the per-pixel Annual_Bioclim_{...}.nc file (built by the bioclim NetCDF
#  builder) instead of the monthly weather stack, and one record per
#  NUTS_ID x Year instead of NUTS_ID x Year x Month (bioclim is inherently
#  annual, no month dimension to loop over).
#
#  spatial_stats() gives genuine bio1_mean/std/p90 -- computed on the
#  per-pixel BIO1-19 values themselves, not approximated from the spread of
#  the raw monthly tas/pr inputs bioclim is derived from.
# ═══════════════════════════════════════════════════════════════════════════

# ─── TOGGLES ──────────────────────────────────────────────────────────────────
RUN_OBS = False
RUN_GCM = True

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
CORES_TO_USE = 64

OUTPUT_DIR = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML/PhaseB"
NUTS3_PATH = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML/NUTS_RG_20M_2024_3035.gpkg"

# Inputs -- outputs of build_annual_bioclim_stack.py (Script 1)
OBS_BIOCLIM_NC = {
    "0.11": os.path.join(OUTPUT_DIR, "Annual_Bioclim_OBS_0.11deg_1955-2025.nc"),
    "0.5":  os.path.join(OUTPUT_DIR, "Annual_Bioclim_OBS_0.5deg_1950-2025.nc"),
}
OBS_BIOCLIM_CSV = {
    "0.11": os.path.join(OUTPUT_DIR, "NUTS3_Bioclim_OBS_0.11deg_1955-2025.csv"),
    "0.5":  os.path.join(OUTPUT_DIR, "NUTS3_Bioclim_OBS_0.5deg_1955-2025.csv"),
}
# Matches the 1955 start already used for the monthly-weather NUTS3 CSV,
# even though the underlying NetCDF starts in 1950.
OBS_YEAR_START = 1955
OBS_YEAR_END   = 2025

MODEL_SCENARIO_MAP = {
    "MIROC6":         ["ssp370"],
    "EC-Earth3-Veg":  ["ssp370", "ssp126"],
    "MPI-ESM1-2-HR":  ["ssp370", "ssp126"],
    "CNRM-ESM2-1":  ["ssp370", "ssp126"],
}
GCM_YEAR_START = 2024
GCM_YEAR_END   = 2100

BIO_VARS = [f"bio{i}" for i in range(1, 20)]


# ─── UTILITY: Normalise dimension/coordinate names ────────────────────────────
def normalise_dims(ds: xr.Dataset) -> xr.Dataset:
    """
    The annual bioclim NetCDF is already written with year/lat/lon dims
    directly (Script 1's own xr.Dataset construction), so this is mostly a
    no-op safety net -- kept for consistency with the other extraction
    script in case an input file ever comes from a different naming
    convention.
    """
    rename_map = {}
    if "latitude" in ds.dims and "lat" not in ds.dims:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.dims and "lon" not in ds.dims:
        rename_map["longitude"] = "lon"
    if "x" in ds.dims and "lon" not in ds.dims:
        rename_map["x"] = "lon"
    if "y" in ds.dims and "lat" not in ds.dims:
        rename_map["y"] = "lat"
    if rename_map:
        ds = ds.rename(rename_map)
    return ds


def spatial_stats(slice_2d):
    """
    Return (mean, std, p90, n_valid) across grid cells for one year, one
    bio variable. Identical definition to the weather-extraction script's
    spatial_stats() -- mean is the area-representative value, std is the
    spatial heterogeneity signal, p90 is the robust hotspot proxy.
    """
    valid = slice_2d[~np.isnan(slice_2d)]
    n = valid.size
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(valid))
    std  = float(np.std(valid)) if n > 1 else 0.0
    p90  = float(np.percentile(valid, 90))
    return mean, std, p90, n

def extract_nuts3_bioclim_worker(nuts_id, geom_json, nc_path, year_start, year_end):
    try:
        with xr.open_dataset(nc_path) as ds:
            ds = normalise_dims(ds)
            ds = ds.rename({"lon": "x", "lat": "y"})   # rioxarray auto-detects x/y natively
            ds = ds.rio.write_crs("EPSG:4326")
            ds      = ds.sel(year=slice(year_start, year_end))
            clipped = ds.rio.clip([geom_json], crs="EPSG:4326", all_touched=True)
            years   = clipped.year.values
            
# ─── WORKER: NUTS3 extraction ─────────────────────────────────────────────────
#def extract_nuts3_bioclim_worker(nuts_id, geom_json, nc_path, year_start, year_end):
#    """
#    For a single NUTS3 region, clips the per-pixel annual bioclim stack and
#    computes spatial mean/std/p90 for each of BIO1-19, for every year in
#    [year_start, year_end]. One record per NUTS_ID x Year (bioclim has no
#    month dimension).
#    """
#    try:
#        with xr.open_dataset(nc_path) as ds:
#            ds = normalise_dims(ds)
            # The annual bioclim NetCDF is hand-built by Script 1 via
            # xr.Dataset(..., coords={"lat": ..., "lon": ...}), which carries
            # no CF standard_name/axis metadata on the lat/lon coordinates.
            # rioxarray's write_crs()/clip() normally auto-detect spatial
            # dims from that metadata (present on disk-read CORDEX/EOBS
            # files, which is why the weather-extraction script needs no
            # explicit call here) -- but with no metadata to detect, it
            # raises "x dimension not found" unless told explicitly.
#            ds = ds.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=False)
#            ds = ds.rio.write_crs("EPSG:4326")
#            ds      = ds.sel(year=slice(year_start, year_end))
#            clipped = ds.rio.clip([geom_json], crs="EPSG:4326", all_touched=True)
#            years   = clipped.year.values

            bio_arrays = {b: clipped[b].values for b in BIO_VARS if b in clipped.variables}
            missing = [b for b in BIO_VARS if b not in bio_arrays]
            if missing:
                print(f"  [Bioclim worker] WARNING for {nuts_id}: missing variables {missing}")

            records = []
            for y_idx, yr in enumerate(years):
                any_var = next(iter(bio_arrays.values()))
                n_valid_cells = int(np.sum(~np.isnan(any_var[y_idx])))
                if n_valid_cells == 0:
                    continue

                row = {"NUTS_ID": nuts_id, "Year": int(yr), "N_Valid_Cells": n_valid_cells}
                for bio_name, arr in bio_arrays.items():
                    mean_, std_, p90_, _ = spatial_stats(arr[y_idx])
                    row[f"{bio_name}_mean"] = mean_
                    row[f"{bio_name}_std"]  = std_
                    row[f"{bio_name}_p90"]  = p90_

                records.append(row)

            return records

    except Exception as e:
        import traceback
        print(f"  [Bioclim worker] ERROR for {nuts_id}: {e}")
        traceback.print_exc()
        return []


# ─── SHARED: Run extraction for one grid file ─────────────────────────────────
def run_bioclim_extraction(nc_path, csv_path, year_start, year_end, polygon_tasks, label):
    """
    Runs parallel NUTS3 bioclim extraction for a single annual bioclim
    NetCDF and saves CSV. Mirrors run_extraction() in the weather-extraction
    script.
    """
    if not os.path.exists(nc_path):
        print(f"  ✗ NetCDF not found, skipping: {nc_path}")
        return False

    if os.path.exists(csv_path):
        print(f"  ✓ CSV already exists, skipping: {os.path.basename(csv_path)}")
        return True

    print(f"\n  Launching NUTS3 bioclim extraction for {label}")
    print(f"  NetCDF : {os.path.basename(nc_path)}")
    print(f"  Years  : {year_start} → {year_end}")
    print(f"  Cores  : {CORES_TO_USE}")

    master = []
    with ProcessPoolExecutor(max_workers=CORES_TO_USE) as ex:
        futures = {
            ex.submit(
                extract_nuts3_bioclim_worker, nid, geo, nc_path, year_start, year_end
            ): nid
            for nid, geo in polygon_tasks
        }
        for fut in as_completed(futures):
            master.extend(fut.result())

    if not master:
        print(f"  ✗ CRITICAL: No records extracted for {label}.")
        return False

    df = pd.DataFrame(master)
    df["NUTS_ID"] = df["NUTS_ID"].astype(str).str.strip()
    df = df.sort_values(["NUTS_ID", "Year"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)

    print(f"\n  ✓ SUCCESS: {os.path.basename(csv_path)}")
    print(f"      Rows    : {len(df)}")
    print(f"      Columns : {len(df.columns)}")
    print(f"      Years   : {df['Year'].min()} — {df['Year'].max()}")

    print(f"      N_Valid_Cells summary: "
          f"min={df['N_Valid_Cells'].min()}, "
          f"median={df['N_Valid_Cells'].median():.0f}, "
          f"max={df['N_Valid_Cells'].max()}")
    n_thin = (df["N_Valid_Cells"] <= 2).sum()
    if n_thin > 0:
        pct_thin = 100 * n_thin / len(df)
        print(f"      ⚠ {n_thin} rows ({pct_thin:.1f}%) have ≤2 valid grid cells — "
              f"mean/p90 will be nearly identical for these; interpret with caution.")

    return True


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("\n" + "="*65)
    print(" NUTS3 BIOCLIM EXTRACTION — mean/std/p90 per BIO1-19")
    print("="*65)
    print(f"  RUN_OBS : {RUN_OBS}")
    print(f"  RUN_GCM : {RUN_GCM}")
    print("="*65)

    print("\nLoading NUTS3 polygons...")
    gdf_all   = gpd.read_file(NUTS3_PATH)
    gdf_nuts3 = gdf_all[gdf_all["LEVL_CODE"] == 3].copy().to_crs("EPSG:4326")
    polygon_tasks = [
        (row["NUTS_ID"], mapping(row["geometry"]))
        for _, row in gdf_nuts3.iterrows()
        if row["geometry"] is not None
    ]
    print(f"Loaded {len(polygon_tasks)} NUTS3 regions.")

    # ── OBS branch ────────────────────────────────────────────────────────────
    if RUN_OBS:
        print(f"\n{'='*65}")
        print(f"  OBS BIOCLIM EXTRACTION ({OBS_YEAR_START}-{OBS_YEAR_END})")
        print(f"{'='*65}")
        for res, nc_path in OBS_BIOCLIM_NC.items():
            run_bioclim_extraction(
                nc_path       = nc_path,
                csv_path      = OBS_BIOCLIM_CSV[res],
                year_start    = OBS_YEAR_START,
                year_end      = OBS_YEAR_END,
                polygon_tasks = polygon_tasks,
                label         = f"OBS {res}° {OBS_YEAR_START}-{OBS_YEAR_END}",
            )
    else:
        print("\n  OBS bioclim extraction is OFF — skipping.")

    # ── GCM branch ────────────────────────────────────────────────────────────
    if RUN_GCM:
        total     = sum(len(ssps) for ssps in MODEL_SCENARIO_MAP.values())
        combo_idx = 0

        for model, scenarios in MODEL_SCENARIO_MAP.items():
            for ssp in scenarios:
                combo_idx += 1
                tag = f"{model}_{ssp}_0.11deg_{GCM_YEAR_START}-{GCM_YEAR_END}"

                print(f"\n{'='*65}")
                print(f"  [{combo_idx}/{total}] GCM: {model} | {ssp.upper()}")
                print(f"{'='*65}")

                run_bioclim_extraction(
                    nc_path       = os.path.join(OUTPUT_DIR, f"Annual_Bioclim_GCM_{model}_{ssp}_0.11deg_2024-2100.nc"),
                    csv_path      = os.path.join(OUTPUT_DIR, f"NUTS3_Bioclim_GCM_{tag}.csv"),
                    year_start    = GCM_YEAR_START,
                    year_end      = GCM_YEAR_END,
                    polygon_tasks = polygon_tasks,
                    label         = f"{model} {ssp.upper()} {GCM_YEAR_START}-{GCM_YEAR_END}",
                )
    else:
        print("\n  GCM bioclim extraction is OFF — skipping.")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n\n" + "="*65)
    print(" EXTRACTION SUMMARY")
    print("="*65)

    if RUN_OBS:
        for res, csv_path in OBS_BIOCLIM_CSV.items():
            status = "✓" if os.path.exists(csv_path) else "✗"
            print(f"  {status} {os.path.basename(csv_path)}")

    if RUN_GCM:
        for model, scenarios in MODEL_SCENARIO_MAP.items():
            for ssp in scenarios:
                tag  = f"{model}_{ssp}_0.11deg_{GCM_YEAR_START}-{GCM_YEAR_END}"
                path = os.path.join(OUTPUT_DIR, f"NUTS3_Bioclim_GCM_{tag}.csv")
                status = "✓" if os.path.exists(path) else "✗"
                print(f"  {status} {os.path.basename(path)}")

    print("="*65)
