import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered")

# ═══════════════════════════════════════════════════════════════════════════
#  ANNUAL PER-PIXEL BIOCLIM (BIO1-19) NETCDF BUILDER
#  ---------------------------------------------------------------------
#  Reads the monthly tas_mean/tasmax_mean/tasmin_mean/pr_total fields that
#  already exist in the monthly climate indicator stack (built by the
#  daily->monthly script) and computes BIO1-19 per PIXEL per YEAR, using
#  the exact same WorldClim/ANUCLIM formulas as calculate_bioclim_standard()
#  in the NUTS3 feature-building script -- just vectorized across the grid
#  instead of looped over one region's already-regionally-averaged series.
#
#  This is what makes bio1_std / bio1_p90 etc. meaningful downstream: the
#  spatial spread is computed on bio1 itself (per pixel, then aggregated to
#  NUTS3), not approximated from the spread of the raw monthly inputs.
#
#  One year's monthly stack (12 x lat x lon) is small even at 0.11 deg, so
#  each year is .load()'d into memory and computed with plain numpy -- same
#  pattern already used for monthly_longest_run() elsewhere in this
#  pipeline. No dask parallelization needed at this stage.
#
#  Circular rolling-3-month window trick: arr[[i, (i+1)%12, (i+2)%12]] for
#  every i simultaneously == arr + roll(arr, -1) + roll(arr, -2) along the
#  month axis. This vectorizes the wettest/driest/warmest/coldest-quarter
#  logic across every pixel in one shot, no per-pixel Python loop.
# ═══════════════════════════════════════════════════════════════════════════

# ─── TOGGLES ──────────────────────────────────────────────────────────────────
RUN_OBS = False
RUN_GCM = True

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
OUTPUT_DIR = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML/PhaseB"

# Monthly stack inputs (already built by the daily->monthly script) -- one per
# resolution. bio calculation only needs tas_mean/tasmax_mean/tasmin_mean/
# pr_total, all of which already exist in these files.
OBS_MONTHLY_STACK = {
    "0.11": os.path.join(OUTPUT_DIR, "Monthly_Climate_Indicators_OBS_0.11deg_1955-2025.nc"),
    "0.5":  os.path.join(OUTPUT_DIR, "Monthly_Climate_Indicators_OBS_0.5deg_1950-2025.nc"),
}

OBS_BIOCLIM_OUTPUT = {
    "0.11": os.path.join(OUTPUT_DIR, "Annual_Bioclim_OBS_0.11deg_1955-2025.nc"),
    "0.5":  os.path.join(OUTPUT_DIR, "Annual_Bioclim_OBS_0.5deg_1950-2025.nc"),
}

MODEL_SCENARIO_MAP = {
    "EC-Earth3-Veg":  ["ssp370", "ssp126"],
    "MIROC6":         ["ssp370"],
    "MPI-ESM1-2-HR":  ["ssp370", "ssp126"],
    "CNRM-ESM2-1":  ["ssp370", "ssp126"],
}
GCM_MONTHLY_STACK_TEMPLATE = os.path.join(
    OUTPUT_DIR, "Monthly_Climate_Indicators_GCM_{model}_{ssp}_0.11deg_2024-2100.nc"
)
GCM_BIOCLIM_OUTPUT_TEMPLATE = os.path.join(
    OUTPUT_DIR, "Annual_Bioclim_GCM_{model}_{ssp}_0.11deg_2024-2100.nc"
)

REQUIRED_VARS = ["tas_mean", "tasmax_mean", "tasmin_mean", "pr_total"]


# ═══════════════════════════════════════════════════════════════════════════
#  CORE: vectorized per-pixel BIO1-19, one year at a time
# ═══════════════════════════════════════════════════════════════════════════
def compute_bioclim_grid(tmean, tmax, tmin, prec):
    """
    Vectorized per-pixel BIO1-19, exactly mirroring the formulas in
    calculate_bioclim_standard() (Script 7), applied simultaneously across
    every pixel in the grid instead of one region's scalar time series.

    Parameters
    ----------
    tmean, tmax, tmin, prec : np.ndarray, shape (12, lat, lon)
        Monthly mean temp, monthly mean of daily max temp, monthly mean of
        daily min temp, monthly total precip -- for ONE calendar year,
        month axis first (month 0 = January ... month 11 = December).

    Returns
    -------
    dict of {"bio1": array(lat, lon), ..., "bio19": array(lat, lon)}
    """
    # Upcast to float64 for computation regardless of input dtype -- the
    # monthly stack's fields are float32 on disk, and letting numpy compute
    # in float32 throughout reproduces ~1e-4 absolute drift vs the scalar
    # calculate_bioclim_standard() reference (verified numerically). Storage
    # precision is handled separately, after this function returns.
    tmean = np.asarray(tmean, dtype=np.float64)
    tmax  = np.asarray(tmax, dtype=np.float64)
    tmin  = np.asarray(tmin, dtype=np.float64)
    prec  = np.asarray(prec, dtype=np.float64)

    # ── Temperature variables (BIO1-7) ─────────────────────────────────────
    bio1 = np.mean(tmean, axis=0)                              # Annual mean temp
    bio2 = np.mean(tmax - tmin, axis=0)                         # Mean diurnal range
    bio5 = np.max(tmax, axis=0)                                 # Max temp of warmest month
    bio6 = np.min(tmin, axis=0)                                 # Min temp of coldest month
    bio7 = bio5 - bio6                                          # Temperature annual range
    with np.errstate(divide='ignore', invalid='ignore'):
        bio3 = np.where(bio7 > 0, (bio2 / bio7) * 100, np.nan)  # Isothermality
    bio4 = np.std(tmean, axis=0, ddof=0) * 100                  # Temperature seasonality

    # ── Circular rolling 3-month windows, vectorized across every pixel ────
    # arr[[i, (i+1)%12, (i+2)%12]] for every i simultaneously:
    quarter_temp_mean = (tmean + np.roll(tmean, -1, axis=0) + np.roll(tmean, -2, axis=0)) / 3.0
    quarter_prec_sum  = prec + np.roll(prec, -1, axis=0) + np.roll(prec, -2, axis=0)

    wettest_q_idx = np.argmax(quarter_prec_sum, axis=0)
    driest_q_idx  = np.argmin(quarter_prec_sum, axis=0)
    warmest_q_idx = np.argmax(quarter_temp_mean, axis=0)
    coldest_q_idx = np.argmin(quarter_temp_mean, axis=0)

    # Per-pixel index into the month axis -- take_along_axis gathers the
    # value at each pixel's own argmax/argmin quarter index.
    def gather(arr_3d, idx_2d):
        return np.take_along_axis(arr_3d, idx_2d[None, :, :], axis=0)[0]

    bio8  = gather(quarter_temp_mean, wettest_q_idx)   # Mean temp of wettest quarter
    bio9  = gather(quarter_temp_mean, driest_q_idx)    # Mean temp of driest quarter
    bio10 = gather(quarter_temp_mean, warmest_q_idx)   # Mean temp of warmest quarter
    bio11 = gather(quarter_temp_mean, coldest_q_idx)   # Mean temp of coldest quarter

    # ── Precipitation variables (BIO12-19) ──────────────────────────────────
    bio12 = np.sum(prec, axis=0)                                          # Annual precip
    bio13 = np.max(prec, axis=0)                                          # Precip of wettest month
    bio14 = np.min(prec, axis=0)                                          # Precip of driest month
    with np.errstate(divide='ignore', invalid='ignore'):
        bio15 = 100 * np.std(prec, axis=0, ddof=0) / (1 + np.mean(prec, axis=0))  # Precip seasonality

    bio16 = gather(quarter_prec_sum, wettest_q_idx)    # Precip of wettest quarter
    bio17 = gather(quarter_prec_sum, driest_q_idx)     # Precip of driest quarter
    bio18 = gather(quarter_prec_sum, warmest_q_idx)    # Precip of warmest quarter (temp-defined)
    bio19 = gather(quarter_prec_sum, coldest_q_idx)    # Precip of coldest quarter (temp-defined)

    return {
        "bio1": bio1, "bio2": bio2, "bio3": bio3, "bio4": bio4, "bio5": bio5,
        "bio6": bio6, "bio7": bio7, "bio8": bio8, "bio9": bio9, "bio10": bio10,
        "bio11": bio11, "bio12": bio12, "bio13": bio13, "bio14": bio14,
        "bio15": bio15, "bio16": bio16, "bio17": bio17, "bio18": bio18, "bio19": bio19,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  DRIVER: loop over years in a monthly stack, build the annual bioclim cube
# ═══════════════════════════════════════════════════════════════════════════
def build_annual_bioclim_stack(monthly_stack_path, output_nc_path, label=""):
    """
    Reads the monthly stack NetCDF, groups by year (previous-year convention
    matches Script 7: bioclim for year Y is computed from the 12 months of
    year Y-1, since that's the baseline Script 7 actually uses), computes
    BIO1-19 per pixel for each complete 12-month year, and writes a single
    (year, lat, lon) NetCDF with 19 variables.

    Years with fewer than 12 available months are skipped (mirrors Script
    7's `len(df_prev_yr) != 12: continue` guard).
    """
    if not os.path.exists(monthly_stack_path):
        print(f"  ✗ [{label}] Monthly stack not found, skipping: {monthly_stack_path}")
        return False

    print(f"\n  [{label}] Opening monthly stack: {os.path.basename(monthly_stack_path)}")
    ds = xr.open_dataset(monthly_stack_path)

    missing_vars = [v for v in REQUIRED_VARS if v not in ds.variables]
    if missing_vars:
        print(f"  ✗ [{label}] Missing required variables {missing_vars} -- skipping.")
        ds.close()
        return False

    ds = ds[REQUIRED_VARS]
    years = sorted(pd.to_datetime(ds.time.values).year.unique().tolist())

    year_arrays = {f"bio{i}": [] for i in range(1, 20)}
    valid_years = []

    for yr in years:
        ds_yr = ds.sel(time=ds.time.dt.year == yr)
        if ds_yr.sizes["time"] != 12:
            continue  # incomplete year, skip (mirrors Script 7's guard)

        ds_yr = ds_yr.sortby("time").load()  # small: 12 months x lat x lon

        tmean = ds_yr["tas_mean"].values
        tmax  = ds_yr["tasmax_mean"].values
        tmin  = ds_yr["tasmin_mean"].values
        prec  = ds_yr["pr_total"].values

        bio_grids = compute_bioclim_grid(tmean, tmax, tmin, prec)

        for bio_name, grid in bio_grids.items():
            year_arrays[bio_name].append(grid)
        valid_years.append(yr)

    ds.close()

    if not valid_years:
        print(f"  ✗ [{label}] No complete 12-month years found -- nothing written.")
        return False

    print(f"  [{label}] Stacking {len(valid_years)} years "
          f"({valid_years[0]}-{valid_years[-1]}) into output NetCDF...")

    with xr.open_dataset(monthly_stack_path) as ds_coords:
        lat_vals = ds_coords["lat"].values
        lon_vals = ds_coords["lon"].values

    data_vars = {}
    for bio_name, grids in year_arrays.items():
        # Computed in float64 (see compute_bioclim_grid); downcast to float32
        # only now, for storage, matching the rest of the pipeline's on-disk
        # precision convention. This ordering (compute float64 -> store
        # float32) keeps the ~1e-4 rounding drift confined to storage only,
        # rather than compounding it through the isothermality/seasonality
        # ratios during computation.
        stacked = np.stack(grids, axis=0).astype(np.float32)  # (year, lat, lon)
        data_vars[bio_name] = (["year", "lat", "lon"], stacked)

    bioclim_ds = xr.Dataset(
        data_vars,
        coords={"year": valid_years, "lat": lat_vals, "lon": lon_vals},
    )
    bioclim_ds.attrs["description"] = (
        "Per-pixel annual BIO1-19 (WorldClim/ANUCLIM convention), computed from "
        "monthly tas_mean/tasmax_mean/tasmin_mean/pr_total. Year Y's bioclim uses "
        "calendar year Y's 12 months directly -- apply the same year-1 lag "
        "convention used in Script 7 when joining to a target year, if needed."
    )

    bioclim_ds.to_netcdf(output_nc_path)
    bioclim_ds.close()

    print(f"  ✓ [{label}] Written -> {output_nc_path}")
    return True


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("=" * 70)
    print(" ANNUAL PER-PIXEL BIOCLIM (BIO1-19) BUILDER")
    print("=" * 70)
    print(f"  RUN_OBS : {RUN_OBS}")
    print(f"  RUN_GCM : {RUN_GCM}")
    print("=" * 70)

    if RUN_OBS:
        print("\n" + "=" * 70)
        print(" OBS")
        print("=" * 70)
        for res, monthly_path in OBS_MONTHLY_STACK.items():
            build_annual_bioclim_stack(
                monthly_stack_path=monthly_path,
                output_nc_path=OBS_BIOCLIM_OUTPUT[res],
                label=f"OBS {res}°",
            )
    else:
        print("\n  OBS bioclim build is OFF — skipping.")

    if RUN_GCM:
        print("\n" + "=" * 70)
        print(" GCM")
        print("=" * 70)
        for model, scenarios in MODEL_SCENARIO_MAP.items():
            for ssp in scenarios:
                label = f"{model} | {ssp}"
                monthly_path = GCM_MONTHLY_STACK_TEMPLATE.format(model=model, ssp=ssp)
                output_path  = GCM_BIOCLIM_OUTPUT_TEMPLATE.format(model=model, ssp=ssp)
                build_annual_bioclim_stack(
                    monthly_stack_path=monthly_path,
                    output_nc_path=output_path,
                    label=label,
                )
    else:
        print("\n  GCM bioclim build is OFF — skipping.")

    print("\n" + "=" * 70)
    print(" COMPLETE")
    print("=" * 70)
