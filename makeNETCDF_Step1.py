import os
import warnings
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=UserWarning, message="Pandas requires version")

# =============================================================================
# CONFIGURATION
# =============================================================================

RESOLUTION_TOGGLE = {
    "0.10": True,
    "0.5": True,
}

RUN_OBS = False  # Set False to skip OBS processing
RUN_GCM = True   # Set False to skip GCM processing

# ── OBS input directories ─────────────────────────────────────────────────────
BASE_DIR_OBS_011 = "/work/ch0636/u301861/phd/deep-esd/EOBS"
BASE_DIR_OBS_022 = "/work/ch0636/u301861/phd/deep-esd/EOBS/EOBS-50"

OBS_FILE_TEMPLATES = {
    "tasmax": "Obs_tasmax_EOBS_{res}deg_1950-2025.nc",
    "hurs":   "Obs_hurs_EOBS_{res}deg_1950-2025.nc",
    "pr":     "Obs_pr_EOBS_{res}deg_1950-2025.nc",
    "tas":    "Obs_tas_EOBS_{res}deg_1950-2025.nc",
    "tasmin": "Obs_tasmin_EOBS_{res}deg_1950-2025.nc",
}

# ── GCM input directories ─────────────────────────────────────────────────────
BASE_DIR_GCM = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/CLMcom-BTU"

GCM_FILE_TEMPLATE = "{ssp}_{var}_{model}_BTU-ICON-CLM_0.11deg_2015-2100_masked.nc"

MODEL_SCENARIO_MAP = {
#    "EC-Earth3-Veg":  ["ssp370", "ssp126"],
#    "MIROC6":          ["ssp370"],
#    "MPI-ESM1-2-HR":  ["ssp370", "ssp126"],
    "CNRM-ESM2-1":  ["ssp370", "ssp126"],
}

GCM_TIME_SLICE = slice("2024-01-01", "2100-12-31")

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML/PhaseB"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Thresholds ────────────────────────────────────────────────────────────────
WET_DAY_THRESHOLD = 1.0  # mm/day (ETCCDI)


# =============================================================================
# HELPERS
# =============================================================================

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


def _longest_run_1d(arr):
    """Return length of longest consecutive True sequence in a 1-D bool array."""
    max_run = 0
    current = 0
    for v in arr:
        if v:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def monthly_longest_run(daily_bool_da):
    """
    For each grid cell, compute the longest consecutive True run within
    each calendar month. Input must be already loaded into memory.
    """
    month_arrays = []
    time_coords  = []
    for t, block in daily_bool_da.resample(time="MS"):
        block_np = block.values.astype(bool)
        result   = np.apply_along_axis(_longest_run_1d, axis=0, arr=block_np)
        month_arrays.append(result)
        time_coords.append(t)

    stacked = np.stack(month_arrays, axis=0).astype(np.float32)
    out = xr.DataArray(
        stacked,
        coords={"time": time_coords, "lat": daily_bool_da.lat, "lon": daily_bool_da.lon},
        dims=["time", "lat", "lon"],
    )
    return out


# =============================================================================
# GRIDDED NETCDF STACK GENERATION
# =============================================================================

def build_monthly_stack(
    tasmax_path, hurs_path, pr_path, tas_path, tasmin_path,
    output_nc_path,
    time_slice=None,
    label="",
):
    """Load daily input files, compute all monthly indices, write unified netCDF."""
    print(f"\n  [{label}] Lazy-loading input files...")
    chunks = {'time': 365, 'lat': 100, 'lon': 100}  #-1 -1
    ds_tasmax = normalise_dims(xr.open_dataset(tasmax_path, chunks=chunks))
    ds_hurs   = normalise_dims(xr.open_dataset(hurs_path,   chunks=chunks))
    ds_pr     = normalise_dims(xr.open_dataset(pr_path,     chunks=chunks))
    ds_tas    = normalise_dims(xr.open_dataset(tas_path,    chunks=chunks))
    ds_tasmin = normalise_dims(xr.open_dataset(tasmin_path, chunks=chunks))

    if time_slice is not None:
        ds_tasmax = ds_tasmax.sel(time=time_slice)
        ds_hurs   = ds_hurs.sel(time=time_slice)
        ds_pr     = ds_pr.sel(time=time_slice)
        ds_tas    = ds_tas.sel(time=time_slice)
        ds_tasmin = ds_tasmin.sel(time=time_slice)


    # ── Step 1: Unit conversions ──────────────────────────────────────────────
    print(f"  [{label}] Unit conversions...")
    t_max_c  = ds_tasmax["tasmax"] - 273.15 if ds_tasmax["tasmax"].max() > 200 else ds_tasmax["tasmax"]
    t_mean_c = ds_tas["tas"] - 273.15 if ds_tas["tas"].max()       > 200 else ds_tas["tas"]
    t_min_c  = ds_tasmin["tasmin"] - 273.15 if ds_tasmin["tasmin"].max() > 200 else ds_tasmin["tasmin"]
    rh_daily    = ds_hurs["hurs"]
    pr_daily_mm = ds_pr["pr"] * 86400.0
    pr_daily_mm.attrs['units'] = 'mm/day'


    # ── Step 2: Daily VPD — write intermediate file to avoid memory blowup ────
    print(f"  [{label}] Computing daily VPD...")
    es_daily  = 0.61078 * np.exp((17.27 * t_max_c) / (t_max_c + 237.3))
    ea_daily  = es_daily * (rh_daily / 100.0)
    vpd_daily = (es_daily - ea_daily).where(lambda x: x >= 0, 0)
    vpd_daily.name = "vpd"
    vpd_daily.attrs['units'] = 'kPa'

    vpd_tmp_path = output_nc_path.replace(".nc", "_tmp_vpd.nc")
    with ProgressBar():
#      vpd_daily.to_dataset(name="vpd").to_netcdf(
#          vpd_tmp_path, engine="netcdf4"
#      ) 
      vpd_daily.to_netcdf(vpd_tmp_path)
#    vpd_daily = xr.open_dataset(vpd_tmp_path, chunks=chunks)["vpd"]
    vpd_daily = xr.open_dataset(vpd_tmp_path, chunks={'time': 365})["vpd"]

    # ── Step 3: Daily threshold masks ────────────────────────────────────────
    # All thresholds below grounded in Culex pipiens-specific (Europe's
    # dominant WNV vector) thermal-performance literature. See reference list
    # for full citations.
    print(f"  [{label}] Building threshold masks...")

    # Hot-humid mask: now tested on tas (daily mean), matching the temperature
    # basis of the cited thermal-suitability literature directly. Favorable
    # band ~22-30°C spans the Cx. pipiens WNV transmission optimum (24.5°C,
    # CI 23.6-25.5) and the field-observed favorable range (22.7-30.2°C).
    # VPD ceiling narrowed from 1.5 to 1.0 kPa, closer to the one empirically
    # tested Cx. pipiens dehydration threshold (0.89 kPa).
    hot_humid_mask   = (t_mean_c >= 22) & (t_mean_c <= 30) & (vpd_daily <= 1.0)

    # Lethal heat / transmission-prohibitive heat: unchanged at >34°C on
    # tasmax. This now sits almost exactly at the Cx. pipiens WNV transmission
    # upper thermal limit (34.9°C, CI 32.9-37.6) rather than being an
    # arbitrary cutoff -- reframed as "transmission-prohibitive" rather than
    # strictly "lethal", since a precise Culex-specific acute adult mortality
    # threshold was not found in peer-reviewed sources.
    lethal_heat_mask = (t_max_c > 34)

    # Warm night: kept at 18°C -- close to the Cx. pipiens WNV transmission
    # lower thermal limit (16.8°C, CI 14.9-17.8). No peer-reviewed source was
    # found pinning an exact nocturnal host-seeking activity threshold, so
    # this is described as "nights within the transmission-favorable thermal
    # zone" rather than a validated biting-activity onset point.
    warm_night_mask  = (t_min_c > 18)

    wet_day_mask     = (pr_daily_mm >= WET_DAY_THRESHOLD)

    # GDD base 18°C: grounded in the Cx. pipiens WNV transmission lower
    # thermal limit (16.8°C) -- this is a transmission-suitability exposure
    # accumulator, NOT a mosquito-developmental-threshold GDD (which the
    # literature places far lower, ~5-11°C for Culex spp. -- a different
    # biological process). Capped at 12 degree-days/day (~30°C-equivalent
    # daily contribution) so very hot days beyond the transmission optimum
    # don't contribute disproportionately more "favorable" accumulation than
    # days nearer the actual optimum -- transmission suitability is unimodal,
    # not monotonically increasing with temperature. Calendar mask removed:
    # the 18°C threshold already yields ~0 contribution in cold months under
    # current climate, and removing the mask lets the accumulation window
    # naturally expand if future winters warm, rather than hard-truncating
    # a genuine climate-change signal.
    daily_gdd = (t_mean_c - 18.0).clip(min=0, max=12)
    daily_gdd.name = "gdd"
    daily_gdd.attrs['units'] = 'degree-days'
    daily_gdd.attrs['long_name'] = (
        "WNV transmission-favorable thermal exposure, base 18C, "
        "capped at 12 degree-days/day"
    )

    # ── Step 4: Standard monthly fields ──────────────────────────────────────
    print(f"  [{label}] Resampling standard monthly fields...")

    monthly_hot_humid_days = hot_humid_mask.resample(time="MS").sum(dim="time").astype(np.float32)
    monthly_hot_humid_days.name = "hot_humid_days"
    monthly_hot_humid_days.attrs['long_name'] = (
        "Count of hot-humid days per month, per grid cell "
        "(22≤tas≤30°C AND VPD≤1.0 kPa)"
    )

    monthly_lethal_heat_days = lethal_heat_mask.resample(time="MS").sum(dim="time").astype(np.float32)
    monthly_lethal_heat_days.name = "lethal_heat_days"
    monthly_lethal_heat_days.attrs['long_name'] = (
        "Count of transmission-prohibitive heat days per month, per grid cell "
        "(tasmax > 34°C)"
    )

    monthly_vpd_mean = vpd_daily.resample(time="MS").mean(dim="time").astype(np.float32)
    monthly_vpd_mean.name = "vpd_mean"

    monthly_pr_total = pr_daily_mm.resample(time="MS").sum(dim="time").astype(np.float32)
    monthly_pr_total.name = "pr_total"

    # ── Step 5: Thermal/vector indices ───────────────────────────────────────
    # NOTE ON NAMING: "hot_humid_spell_length" and "warm_night_spell_length"
    # (formerly "spell_max" / "warm_nights_spell_max") are the CELL-LEVEL
    # longest-consecutive-run variables. The "_length" suffix makes clear
    # this is a duration measured in days, not a spatial aggregation — the
    # spatial mean/p90 aggregation happens later, in the NUTS3 extraction
    # script, and is applied on top of this cell-level value.
    print(f"  [{label}] [1/7] Hot-humid spell length (cell-level longest run)...")
    monthly_hot_humid_spell_length = monthly_longest_run(hot_humid_mask.load())
    monthly_hot_humid_spell_length.name = "hot_humid_spell_length"
    monthly_hot_humid_spell_length.attrs['long_name'] = (
        "Longest consecutive hot-humid spell within the month, per grid cell "
        "(22≤tas≤30°C AND VPD≤1.0 kPa)"
    )
    monthly_hot_humid_spell_length.attrs['units'] = 'count_days'

    print(f"  [{label}] [2/7] GDD fields...")
    monthly_gdd_total = daily_gdd.resample(time="MS").sum(dim="time").astype(np.float32)
    monthly_gdd_total.name = "gdd_total"
    monthly_gdd_total.attrs['long_name'] = (
        "Monthly accumulated WNV transmission-favorable thermal exposure, "
        "base 18°C, daily contribution capped at 12 degree-days (no calendar restriction)"
    )
    monthly_gdd_total.attrs['units'] = 'degree-days'

    print(f"  [{label}] [3/7] Warm-night spell length (cell-level longest run)...")
    monthly_warm_night_spell_length = monthly_longest_run(warm_night_mask.load())
    monthly_warm_night_spell_length.name = "warm_night_spell_length"
    monthly_warm_night_spell_length.attrs['long_name'] = (
        "Longest consecutive warm-night spell within the month, per grid cell "
        "(Tmin > 18°C)"
    )
    monthly_warm_night_spell_length.attrs['units'] = 'count_days'

    print(f"  [{label}] [4/7] tmin_frac_above_18...")
    monthly_tmin_frac_above_18 = warm_night_mask.resample(time="MS").mean(dim="time").astype(np.float32)
    monthly_tmin_frac_above_18.name = "tmin_frac_above_18"
    monthly_tmin_frac_above_18.attrs['long_name'] = "Fraction of nights with Tmin > 18°C"
    monthly_tmin_frac_above_18.attrs['units'] = 'fraction'

    # ── Step 6: Hydroclimate / ETCCDI indices ─────────────────────────────────
    print(f"  [{label}] [5/7] R1MM...")
    monthly_r1mm = wet_day_mask.resample(time="MS").sum(dim="time").astype(np.float32)
    monthly_r1mm.name = "r1mm"
    monthly_r1mm.attrs['long_name'] = f"Monthly number of wet days (pr >= {WET_DAY_THRESHOLD} mm/day)"
    monthly_r1mm.attrs['units'] = 'count_days'

    print(f"  [{label}] [6/7] CWD (Consecutive Wet Days — standard ETCCDI index)...")
    monthly_cwd = monthly_longest_run(wet_day_mask.load())
    monthly_cwd.name = "cwd"
    monthly_cwd.attrs['long_name'] = f"Longest consecutive wet-day spell (pr >= {WET_DAY_THRESHOLD} mm/day)"
    monthly_cwd.attrs['units'] = 'count_days'

    print(f"  [{label}] [7/7] Rx5day (Maximum 5-day precipitation total)...")
    monthly_rx5day = pr_daily_mm.rolling(time=5, min_periods=5).sum().resample(time="MS").max(dim="time").astype(np.float32)
    monthly_rx5day.name = "rx5day"
    monthly_rx5day.attrs['long_name'] = "Monthly maximum consecutive 5-day precipitation total"
    monthly_rx5day.attrs['units'] = 'mm'

    monthly_sdii = (monthly_pr_total / monthly_r1mm).where(monthly_r1mm > 0).astype(np.float32)
    monthly_sdii.name = "sdii"
    monthly_sdii.attrs['long_name'] = "Simple Daily Intensity Index (mean precipitation on wet days)"
    monthly_sdii.attrs['units'] = 'mm/day'

    # ── Step 7: Standard monthly mean/max/min temperature fields ──────────────
    # These feed BOTH the NUTS3 spatial-stats step AND the standard BIO1-19
    # calculation downstream (which requires monthly MEAN tasmax/tasmin, not
    # an absolute daily extreme).
    monthly_tasmax_mean = t_max_c.resample(time="MS").mean(dim="time").rename("tasmax_mean").astype(np.float32)
    monthly_tas_mean    = t_mean_c.resample(time="MS").mean(dim="time").rename("tas_mean").astype(np.float32)
    monthly_tasmin_mean = t_min_c.resample(time="MS").mean(dim="time").rename("tasmin_mean").astype(np.float32)
    monthly_tasmin_mean.attrs['long_name'] = "Monthly mean of daily minimum temperature"
    monthly_tasmin_mean.attrs['units'] = 'degC'

    # ── Step 8: Merge and write ───────────────────────────────────────────────
    print(f"  [{label}] Merging and writing netCDF...")
    monthly_stack = xr.merge([
        monthly_hot_humid_days,
        monthly_lethal_heat_days,
        monthly_vpd_mean,
        monthly_pr_total,
        monthly_tasmax_mean,
        monthly_tas_mean,
        monthly_tasmin_mean,
        monthly_hot_humid_spell_length,
        monthly_gdd_total,
        monthly_warm_night_spell_length,
        monthly_tmin_frac_above_18,
        monthly_r1mm,
        monthly_cwd,
        monthly_rx5day,
        monthly_sdii,
    ])

    with ProgressBar():
        monthly_stack.to_netcdf(output_nc_path)

    # Cleanup temp VPD file and open datasets
#    os.remove(vpd_tmp_path)
    for ds in [ds_tasmax, ds_hurs, ds_pr, ds_tas, ds_tasmin]:
        ds.close()

    print(f"  [{label}] netCDF written -> {output_nc_path}")
    return output_nc_path


# =============================================================================
# MAIN EXECUTION LOOP
# =============================================================================

if __name__ == "__main__":

    # =========================================================================
    # OBS PROCESSING
    # =========================================================================

    if not RUN_OBS:
        print("=" * 70)
        print("OBS PROCESSING — SKIPPED (RUN_OBS=False)")
        print("=" * 70)
    else:
        print("=" * 70)
        print("OBS PROCESSING")
        print("=" * 70)

        for res, is_active in RESOLUTION_TOGGLE.items():
            if not is_active:
                print(f"  Resolution {res}° is OFF. Skipping.")
                continue

            print(f"\n  Resolution: {res}°")
            obs_dir = BASE_DIR_OBS_011 if res == "0.10" else BASE_DIR_OBS_022
            obs_nc_path = os.path.join(
                OUTPUT_DIR, f"Monthly_Climate_Indicators_OBS_{res}deg_1950-2025.nc"
            )

            build_monthly_stack(
                tasmax_path=os.path.join(obs_dir, OBS_FILE_TEMPLATES["tasmax"].format(res=res)),
                hurs_path  =os.path.join(obs_dir, OBS_FILE_TEMPLATES["hurs"].format(res=res)),
                pr_path    =os.path.join(obs_dir, OBS_FILE_TEMPLATES["pr"].format(res=res)),
                tas_path   =os.path.join(obs_dir, OBS_FILE_TEMPLATES["tas"].format(res=res)),
                tasmin_path=os.path.join(obs_dir, OBS_FILE_TEMPLATES["tasmin"].format(res=res)),
                output_nc_path=obs_nc_path,
                time_slice=None,
                label=f"OBS {res}°",
            )

    # =========================================================================
    # GCM PROCESSING
    # =========================================================================

    if not RUN_GCM:
        print("\n" + "=" * 70)
        print("GCM PROCESSING — SKIPPED (RUN_GCM=False)")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("GCM PROCESSING")
        print("=" * 70)

        for model, scenarios in MODEL_SCENARIO_MAP.items():
            for ssp in scenarios:

                label     = f"{model} | {ssp}"
                model_dir = os.path.join(
                    BASE_DIR_GCM, model, "debiased_output", "masked"
                )

                def gcm_path(var):
                    return os.path.join(
                        model_dir,
                        GCM_FILE_TEMPLATE.format(ssp=ssp, var=var, model=model)
                    )

                required = {v: gcm_path(v) for v in ["tasmax", "hurs", "pr", "tas", "tasmin"]}
                missing  = [p for p in required.values() if not os.path.exists(p)]
                if missing:
                    print(f"\n  [{label}] Skipping — missing files:")
                    for p in missing:
                        print(f"    {p}")
                    continue

                print(f"\n  {label}")

                gcm_nc_path = os.path.join(
                    OUTPUT_DIR,
                    f"Monthly_Climate_Indicators_GCM_{model}_BTU-ICON-CLM_{ssp}_0.11deg_2024-2100.nc"
                )

                build_monthly_stack(
                    tasmax_path=required["tasmax"],
                    hurs_path  =required["hurs"],
                    pr_path    =required["pr"],
                    tas_path   =required["tas"],
                    tasmin_path=required["tasmin"],
                    output_nc_path=gcm_nc_path,
                    time_slice=GCM_TIME_SLICE,
                    label=label,
                )

    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)
    print(f"\nAll netCDF outputs saved to:\n{OUTPUT_DIR}")
