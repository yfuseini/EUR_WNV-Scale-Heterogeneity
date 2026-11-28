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

# ─── TOGGLES ──────────────────────────────────────────────────────────────────
RUN_OBS = False    # Extract EOBS 1980-2025 CSV
RUN_GCM = True     # Extract future GCM CSVs (flip True once NetCDFs are ready)

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
CORES_TO_USE = 64

# Point directly to where the NetCDF script writes outputs
OUTPUT_DIR = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML/PhaseB"
NUTS3_PATH  = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML/secondset/NUTS_RG_20M_2024_3035.gpkg"

# OBS NetCDF path mapping
OBS_NC_PATH  = os.path.join(OUTPUT_DIR, "Monthly_Climate_Indicators_OBS_0.5deg_1950-2025.nc")
OBS_CSV_PATH = os.path.join(OUTPUT_DIR, "NUTS3_Climate_Indicators_OBS_0.11deg_1955-2025.csv")

# OBS time slice
OBS_TIME_START = "1955-01-01"
OBS_TIME_END   = "2025-12-31"

# GCM model → scenario map
MODEL_SCENARIO_MAP = {
    "MIROC6":         ["ssp370"],
   "EC-Earth3-Veg":   ["ssp370", "ssp126"],
   "MPI-ESM1-2-HR":   ["ssp370", "ssp126"],
   "CNRM-ESM2-1":     ["ssp370", "ssp126"],
}

# GCM time slice
GCM_TIME_START = "2024-01-01"
GCM_TIME_END   = "2100-12-31"


# ─── UTILITY: Normalise dimension/coordinate names ────────────────────────────
def normalise_dims(ds: xr.Dataset) -> xr.Dataset:
    rename_map = {}
    if "valid_time" in ds.dims and "time" not in ds.dims:
        rename_map["valid_time"] = "time"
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
    if "expver" in ds.dims:
        ds = ds.isel(expver=0, drop=True)
    return ds


def spatial_stats(slice_2d):
    """
    Return (mean, std, p90, n_valid) across grid cells for one time step.
    This is the core heterogeneity-representing aggregation:
      - mean: area-representative "typical" value
      - std : spatial heterogeneity across cells within the NUTS3 polygon
      - p90 : robust hotspot signal (not dictated by a single edge cell,
              unlike a strict spatial max)
      - n_valid: diagnostic cell count — NOT fed to the model, but persisted
                 so small-region / edge-cell reliability can be checked later.
    """
    valid = slice_2d[~np.isnan(slice_2d)]
    n = valid.size
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(valid))
    std  = float(np.std(valid)) if n > 1 else 0.0
    p90  = float(np.percentile(valid, 90))
    return mean, std, p90, n


# ─── WORKER: NUTS3 extraction ─────────────────────────────────────────────────
def extract_nuts3_worker(nuts_id, geom_json, nc_path, time_start, time_end):
    """
    For a single NUTS3 region, clips the monthly indicator stack and computes
    spatial mean/std/p90 aggregations across all grid cells within the polygon
    boundary. No spatial max is used (see spatial_stats docstring) — p90 is
    the robust hotspot proxy instead, avoiding single-edge-cell sensitivity
    and cell-count-dependent noise in small NUTS3 units.

    hot_humid_spell_length and warm_night_spell_length are already
    cell-level "longest consecutive run" variables computed upstream in the
    NetCDF builder; only mean/p90 are taken here (no further "max" stacking
    on top of an already-extreme cell value).
    """
    try:
        with xr.open_dataset(nc_path) as ds:
            ds      = normalise_dims(ds).rio.write_crs("EPSG:4326")
            ds      = ds.sel(time=slice(time_start, time_end))
            clipped = ds.rio.clip([geom_json], crs="EPSG:4326", all_touched=True)
            times   = pd.to_datetime(clipped.time.values)

            # ── Load all fields from NetCDF stack ─────────────────────────────
            hhd         = clipped["hot_humid_days"].values
            lhd         = clipped["lethal_heat_days"].values
            vpd_arr     = clipped["vpd_mean"].values
            t_max_mean  = clipped["tasmax_mean"].values
            t_mean      = clipped["tas_mean"].values
            t_min_mean  = clipped["tasmin_mean"].values
            pr          = clipped["pr_total"].values
            tmin_frac   = clipped["tmin_frac_above_18"].values
            hh_spell    = clipped["hot_humid_spell_length"].values
            gdd         = clipped["gdd_total"].values
            wn_spell    = clipped["warm_night_spell_length"].values
            r1mm        = clipped["r1mm"].values
            cwd         = clipped["cwd"].values
            rx5day      = clipped["rx5day"].values
            sdii        = clipped["sdii"].values

            records = []
            for t_idx, t_val in enumerate(times):

                n_valid_cells = int(np.sum(~np.isnan(t_max_mean[t_idx])))
                if n_valid_cells == 0:
                    continue

                # ── Core thermal/moisture variables: mean + std + p90 ─────────
                hhd_mean, hhd_std, hhd_p90, _       = spatial_stats(hhd[t_idx])
                lhd_mean, lhd_std, lhd_p90, _       = spatial_stats(lhd[t_idx])
                vpd_mean_, vpd_std, vpd_p90, _      = spatial_stats(vpd_arr[t_idx])
                tmax_mean_, tmax_std, tmax_p90, _   = spatial_stats(t_max_mean[t_idx])
                tas_mean_, tas_std, tas_p90, _       = spatial_stats(t_mean[t_idx])
                tmin_mean_, tmin_std, tmin_p90, _   = spatial_stats(t_min_mean[t_idx])
                pr_mean_, pr_std, pr_p90, _          = spatial_stats(pr[t_idx])
                tmin_frac_mean_, _, _, _             = spatial_stats(tmin_frac[t_idx])
                gdd_mean_, gdd_std, gdd_p90, _       = spatial_stats(gdd[t_idx])
                r1mm_mean_, r1mm_std, r1mm_p90, _    = spatial_stats(r1mm[t_idx])
                cwd_mean_, cwd_std, cwd_p90, _        = spatial_stats(cwd[t_idx])
                rx5day_mean_, rx5day_std, rx5day_p90, _ = spatial_stats(rx5day[t_idx])
                sdii_mean_, _, _, _                  = spatial_stats(sdii[t_idx])

                # ── Already-temporally-extremized variables: mean + p90 only ──
                hh_spell_mean_, _, hh_spell_p90, _  = spatial_stats(hh_spell[t_idx])
                wn_spell_mean_, _, wn_spell_p90, _  = spatial_stats(wn_spell[t_idx])

                records.append({
                    "NUTS_ID": nuts_id,
                    "Year":    t_val.year,
                    "Month":   t_val.month,
                    "N_Valid_Cells": n_valid_cells,  # diagnostic only — not a model feature

                    # ── Standard climate fields: mean / std / p90 ─────────────
                    "hot_humid_days_mean": hhd_mean, "hot_humid_days_std": hhd_std, "hot_humid_days_p90": hhd_p90,
                    "lethal_heat_days_mean": lhd_mean, "lethal_heat_days_std": lhd_std, "lethal_heat_days_p90": lhd_p90,
                    "vpd_mean": vpd_mean_, "vpd_std": vpd_std, "vpd_p90": vpd_p90,
                    "tasmax_mean": tmax_mean_, "tasmax_std": tmax_std, "tasmax_p90": tmax_p90,
                    "tas_mean": tas_mean_, "tas_std": tas_std, "tas_p90": tas_p90,
                    "tasmin_mean": tmin_mean_, "tasmin_std": tmin_std, "tasmin_p90": tmin_p90,
                    "pr_total_mean": pr_mean_, "pr_total_std": pr_std, "pr_total_p90": pr_p90,
                    "tmin_frac_above_18": tmin_frac_mean_,

                    # ── Hazard spell/duration indices — mean + p90 only ───────
                    "hot_humid_spell_length_mean": hh_spell_mean_, "hot_humid_spell_length_p90": hh_spell_p90,
                    "warm_night_spell_length_mean": wn_spell_mean_, "warm_night_spell_length_p90": wn_spell_p90,

                    # ── GDD, hydroclimate, remaining fields ───────────────────
                    "gdd_total_mean": gdd_mean_, "gdd_total_std": gdd_std, "gdd_total_p90": gdd_p90,
                    "cwd_mean": cwd_mean_, "cwd_std": cwd_std, "cwd_p90": cwd_p90,
                    "r1mm_mean": r1mm_mean_, "r1mm_std": r1mm_std, "r1mm_p90": r1mm_p90,
                    "rx5day_mean": rx5day_mean_, "rx5day_std": rx5day_std, "rx5day_p90": rx5day_p90,
                    "sdii_mean": sdii_mean_,
                })

            return records

    except Exception as e:
        import traceback
        print(f"  [NUTS3 worker] ERROR for {nuts_id}: {e}")
        traceback.print_exc()
        return []


# ─── SHARED: Run extraction for one grid file ─────────────────────────────────
def run_extraction(nc_path, csv_path, time_start, time_end, polygon_tasks, label):
    """
    Runs parallel NUTS3 extraction for a single NetCDF and saves CSV.
    Shared by both OBS and GCM branches.
    """
    if not os.path.exists(nc_path):
        print(f"  ✗ NetCDF not found, skipping: {nc_path}")
        return False

    if os.path.exists(csv_path):
        print(f"  ✓ CSV already exists, skipping: {os.path.basename(csv_path)}")
        return True

    print(f"\n  Launching NUTS3 extraction for {label}")
    print(f"  NetCDF : {os.path.basename(nc_path)}")
    print(f"  Period : {time_start} → {time_end}")
    print(f"  Cores  : {CORES_TO_USE}")

    master = []
    with ProcessPoolExecutor(max_workers=CORES_TO_USE) as ex:
        futures = {
            ex.submit(
                extract_nuts3_worker, nid, geo, nc_path, time_start, time_end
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
    df.to_csv(csv_path, index=False)

    print(f"\n  ✓ SUCCESS: {os.path.basename(csv_path)}")
    print(f"      Rows    : {len(df)}")
    print(f"      Columns : {len(df.columns)}")
    print(f"      Years   : {df['Year'].min()} — {df['Year'].max()}")

    # Quick diagnostic on grid-cell coverage — worth a glance after every run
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
    print(" NUTS3 CLIMATE EXTRACTION — UNIFIED PIPELINE (v2: mean/std/p90)")
    print("="*65)
    print(f"  RUN_OBS : {RUN_OBS}")
    print(f"  RUN_GCM : {RUN_GCM}")
    print("="*65)

    # ── Load NUTS3 polygons once ───────────────────────────────────────────────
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
        print(f"  OBS EXTRACTION (1950-2025)")
        print(f"{'='*65}")
        run_extraction(
            nc_path       = OBS_NC_PATH,
            csv_path      = OBS_CSV_PATH,
            time_start    = OBS_TIME_START,
            time_end      = OBS_TIME_END,
            polygon_tasks = polygon_tasks,
            label         = "OBS 1950-2025",
        )
    else:
        print("\n  OBS extraction is OFF — skipping.")

    # ── GCM branch ────────────────────────────────────────────────────────────
    if RUN_GCM:
        total     = sum(len(ssps) for ssps in MODEL_SCENARIO_MAP.values())
        combo_idx = 0

        for model, scenarios in MODEL_SCENARIO_MAP.items():
            for ssp in scenarios:
                combo_idx += 1
                tag = f"{model}_{ssp}_0.11deg_2024-2100"

                print(f"\n{'='*65}")
                print(f"  [{combo_idx}/{total}] GCM: {model} | {ssp.upper()}")
                print(f"{'='*65}")

                run_extraction(
                    nc_path       = os.path.join(
                        OUTPUT_DIR,
                        f"Monthly_Climate_Indicators_GCM_{tag}.nc"
                    ),
                    csv_path      = os.path.join(
                        OUTPUT_DIR,
                        f"NUTS3_Climate_Indicators_GCM_{tag}.csv"
                    ),
                    time_start    = GCM_TIME_START,
                    time_end      = GCM_TIME_END,
                    polygon_tasks = polygon_tasks,
                    label         = f"{model} {ssp.upper()} 2024-2100",
                )
    else:
        print("\n  GCM extraction is OFF — skipping.")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n\n" + "="*65)
    print(" EXTRACTION SUMMARY")
    print("="*65)

    if RUN_OBS:
        status = "✓" if os.path.exists(OBS_CSV_PATH) else "✗"
        print(f"  {status} {os.path.basename(OBS_CSV_PATH)}")

    if RUN_GCM:
        for model, scenarios in MODEL_SCENARIO_MAP.items():
            for ssp in scenarios:
                tag  = f"{model}_{ssp}_0.11deg_2024-2100"
                path = os.path.join(OUTPUT_DIR, f"NUTS3_Climate_Indicators_GCM_{tag}.csv")
                status = "✓" if os.path.exists(path) else "✗"
                print(f"  {status} {os.path.basename(path)}")

    print("="*65)
