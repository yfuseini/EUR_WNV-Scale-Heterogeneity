import os
import warnings
import numpy as np
import pandas as pd

# ─── TOGGLES ──────────────────────────────────────────────────────────────────
RUN_OBS = False    # Generate OBS 8 files (Tuning + Production 1956-2025)
RUN_GCM = True     # Generate GCM 20 files (4 quarters × 5 combinations 2026-2100)

# ─── PATH CONFIGURATION ───────────────────────────────────────────────────────
GRID_INDICATORS_DIR = "/work/ch0636/u301861/phd/EURO-CORDEX/EUR-CMIP6/WNV_ML"
PHASE_A_DIR         = os.path.join(GRID_INDICATORS_DIR, "PhaseB")
PHASE_B_DIR         = os.path.join(GRID_INDICATORS_DIR, "PhaseB")  # bioclim CSVs live here

# OBS input
OBS_INPUT_CSV   = os.path.join(PHASE_A_DIR, "NUTS3_Climate_Indicators_OBS_0.11deg_1955-2025.csv")
# CONFIRM this matches the actual resolution/path Script 4 wrote to for OBS
OBS_BIOCLIM_CSV = os.path.join(PHASE_B_DIR, "NUTS3_Bioclim_OBS_0.11deg_1955-2025.csv")

# WNV cases (OBS only)
WNV_CASES_CSV = os.path.join(GRID_INDICATORS_DIR, "ECDC_WNV_2008_2025_merged.csv")

# OBS output registry — 8 files
OBS_OUTPUT_REGISTRY = {
    "Q1_Tuning":      os.path.join(PHASE_A_DIR, "Features1_Q1_0.11_Tuning_2010-2022.csv"),
    "Q1_Production":  os.path.join(PHASE_A_DIR, "Features1_Q1_0.11_Production_1956-2025.csv"),
    "Q2_Tuning":      os.path.join(PHASE_A_DIR, "Features1_Q2_0.11_Tuning_2010-2022.csv"),
    "Q2_Production":  os.path.join(PHASE_A_DIR, "Features1_Q2_0.11_Production_1956-2025.csv"),
    "Q3_Tuning":      os.path.join(PHASE_A_DIR, "Features1_Q3_0.11_Tuning_2010-2022.csv"),
    "Q3_Production":  os.path.join(PHASE_A_DIR, "Features1_Q3_0.11_Production_1956-2025.csv"),
    "Q4_Tuning":      os.path.join(PHASE_A_DIR, "Features1_Q4_0.11_Tuning_2010-2022.csv"),
    "Q4_Production":  os.path.join(PHASE_A_DIR, "Features1_Q4_0.11_Production_1956-2025.csv"),
}

# GCM model → scenario map
MODEL_SCENARIO_MAP = {
#    "EC-Earth3-Veg":  ["ssp370", "ssp126"],
#    "MIROC6":         ["ssp370"],
#    "MPI-ESM1-2-HR":  ["ssp370", "ssp126"],
    "CNRM-ESM2-1":    ["ssp370", "ssp126"],
}

# ─── WEATHER COLUMNS ──────────────────────────────────────────────────────────
WEATHER_COLS = [
    'hot_humid_days_mean', 'hot_humid_days_std', 'hot_humid_days_p90',
    'lethal_heat_days_mean', 'lethal_heat_days_std', 'lethal_heat_days_p90',
    'vpd_mean', 'vpd_std', 'vpd_p90',
    'tasmax_mean', 'tasmax_std', 'tasmax_p90',
    'tas_mean', 'tas_std', 'tas_p90',
    'tasmin_mean', 'tasmin_std', 'tasmin_p90',
    'pr_total_mean', 'pr_total_std', 'pr_total_p90',
    'tmin_frac_above_18',
    'hot_humid_spell_length_mean', 'hot_humid_spell_length_p90',
    'warm_night_spell_length_mean', 'warm_night_spell_length_p90',
    'gdd_total_mean', 'gdd_total_std', 'gdd_total_p90',
    'cwd_mean', 'cwd_std', 'cwd_p90',
    'r1mm_mean', 'r1mm_std', 'r1mm_p90',
    'rx5day_mean', 'rx5day_std', 'rx5day_p90',
    'sdii_mean',
]

# Bio1-19 spatial stats, precomputed by the bioclim NUTS3 extraction script
# (mean/std/p90 per pixel, aggregated within each NUTS3 polygon).
BIO_STAT_COLS = [f"bio{i}_{stat}" for i in range(1, 20) for stat in ("mean", "std", "p90")]

# Columns that are genuinely additive accumulators and should be SUMMED across
# the growing window rather than averaged.
GROWING_WINDOW_SUM_COLS = {'gdd_total_mean', 'pr_total_mean'}


# ─── GROWING WINDOW AGGREGATION ───────────────────────────────────────────────
def aggregate_growing_window(df_curr_year, max_month):
    """
    Aggregates weather columns across months 1 to max_month of the current
    year. Only genuinely additive accumulators (GDD, precipitation totals)
    are summed; everything else — including all _std and _p90 fields — is
    averaged across the months in the window.
    """
    df_window = df_curr_year[df_curr_year['Month'] <= max_month]

    aggregated_features = {}
    for col in WEATHER_COLS:
        if col not in df_window.columns:
            aggregated_features[f"w_{col}"] = np.nan
            continue

        if col in GROWING_WINDOW_SUM_COLS:
            aggregated_features[f"w_{col}"] = df_window[col].sum()
        else:
            aggregated_features[f"w_{col}"] = df_window[col].mean()

    return aggregated_features


# ─── BIOCLIM LOOKUP ────────────────────────────────────────────────────────────
def load_bioclim_index(bioclim_csv):
    """
    Loads the precomputed NUTS3 bioclim CSV (Script 4 output: bio{i}_mean/
    std/p90 per NUTS_ID x Year) and indexes it by (NUTS_ID, Year) for fast
    per-row lookup. The baseline year used at join time is (target_year - 1),
    matching the existing preceding-year bioclim convention.
    """
    df = pd.read_csv(bioclim_csv)
    df['NUTS_ID'] = df['NUTS_ID'].astype(str).str.strip()
    missing = [c for c in BIO_STAT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Bioclim CSV missing expected columns: {missing}")
    return df.set_index(['NUTS_ID', 'Year'])


# ─── OBS PROCESSING ───────────────────────────────────────────────────────────
def run_obs(obs_csv, bioclim_csv, cases_csv, output_registry):
    print("\n" + "="*70)
    print(" OBS PROCESSING — 1956-2025")
    print("="*70)

    df_master = pd.read_csv(obs_csv)
    df_master['NUTS_ID'] = df_master['NUTS_ID'].astype(str).str.strip()
    df_master = df_master.sort_values(["NUTS_ID", "Year", "Month"]).reset_index(drop=True)

    df_bioclim = load_bioclim_index(bioclim_csv)

    has_cases = False
    df_cases_annual = pd.DataFrame()

    if os.path.exists(cases_csv):
        df_cases = pd.read_csv(cases_csv)
        df_cases = df_cases.rename(columns={'RegionCode': 'NUTS_ID', 'Time': 'Year'})
        df_cases['NUTS_ID'] = df_cases['NUTS_ID'].astype(str).str.strip()
        df_cases['Year']    = df_cases['Year'].astype(int)

        df_cases_annual = (
            df_cases.groupby(["NUTS_ID", "Year"])["NumValue"]
            .sum().reset_index()
        )
        df_cases_annual["WNV_Status"] = (df_cases_annual["NumValue"] > 0).astype(int)
        df_cases_annual = df_cases_annual[["NUTS_ID", "Year", "WNV_Status"]]
        has_cases = True

    unique_nuts = df_master['NUTS_ID'].unique()
    years       = sorted(df_master['Year'].unique())

    master_storage = {
        "Q1_Tuning": [], "Q1_Production": [],
        "Q2_Tuning": [], "Q2_Production": [],
        "Q3_Tuning": [], "Q3_Production": [],
        "Q4_Tuning": [], "Q4_Production": [],
    }

    n_skipped_no_bioclim = 0

    for nuts in unique_nuts:
        df_region = df_master[df_master['NUTS_ID'] == nuts]

        for yr in years:
            if yr == 1980:
                continue

            df_prev_yr = df_region[df_region['Year'] == (yr - 1)].sort_values("Month")
            df_curr_yr = df_region[df_region['Year'] == yr].sort_values("Month")

            if len(df_prev_yr) != 12 or len(df_curr_yr) != 12:
                continue

            # ── Preceding-year bioclim baseline (BIO1-19 mean/std/p90),
            #    looked up from the precomputed pixel-level NUTS3 bioclim CSV ──
            bio_key = (nuts, yr - 1)
            if bio_key not in df_bioclim.index:
                n_skipped_no_bioclim += 1
                continue
            bio_baseline = df_bioclim.loc[bio_key, BIO_STAT_COLS].to_dict()

            tuning_target, production_target = np.nan, np.nan
            if has_cases:
                match = df_cases_annual[(df_cases_annual['NUTS_ID'] == nuts) & (df_cases_annual['Year'] == yr)]
                actual_label = match['WNV_Status'].values[0] if not match.empty else 0
                if 2010 <= yr <= 2022: tuning_target = actual_label
                if 2010 <= yr <= 2025: production_target = actual_label

            window_limits = {"Q1": 3, "Q2": 6, "Q3": 9, "Q4": 12}
            for q_label, max_m in window_limits.items():
                weather_features = aggregate_growing_window(df_curr_yr, max_m)

                base_row = {
                    "NUTS_ID": nuts,
                    "Year":    yr,
                    **bio_baseline,
                    **weather_features,
                }

                if 2010 <= yr <= 2022:
                    master_storage[f"{q_label}_Tuning"].append({**base_row, "WNV_Status": tuning_target})
                master_storage[f"{q_label}_Production"].append({**base_row, "WNV_Status": production_target})

    if n_skipped_no_bioclim:
        print(f"  ⚠ Skipped {n_skipped_no_bioclim} NUTS_ID/Year rows with no matching bioclim baseline.")

    print("Step 4: Writing 8 OBS output files...")
    for key, records in master_storage.items():
        df_out = pd.DataFrame(records)
        df_out.to_csv(output_registry[key], index=False)
        print(f"  -> {os.path.basename(output_registry[key])} | Rows: {len(df_out)} | Cols: {len(df_out.columns)}")


# ─── GCM PROCESSING ───────────────────────────────────────────────────────────
def run_gcm(gcm_dir, bioclim_dir, output_dir, model_scenario_map):
    print("\n" + "="*70)
    print(" GCM PROCESSING — 2025-2100")
    print("="*70)

    for model, scenarios in model_scenario_map.items():
        for ssp in scenarios:
            tag       = f"{model}_{ssp}_0.11deg_2024-2100"
            input_csv = os.path.join(gcm_dir, f"NUTS3_Climate_Indicators_GCM_{tag}.csv")
            bioclim_csv = os.path.join(bioclim_dir, f"NUTS3_Bioclim_GCM_{tag}.csv")

            if not os.path.exists(input_csv) or not os.path.exists(bioclim_csv):
                continue

            df_master = pd.read_csv(input_csv)
            df_master['NUTS_ID'] = df_master['NUTS_ID'].astype(str).str.strip()
            df_master = df_master.sort_values(["NUTS_ID", "Year", "Month"]).reset_index(drop=True)

            df_bioclim = load_bioclim_index(bioclim_csv)

            unique_nuts = df_master['NUTS_ID'].unique()
            years       = sorted(df_master['Year'].unique())
            quarter_storage = {"Q1": [], "Q2": [], "Q3": [], "Q4": []}
            n_skipped_no_bioclim = 0

            for nuts in unique_nuts:
                df_region = df_master[df_master['NUTS_ID'] == nuts]

                for yr in years:
                    if yr == 2024:
                        continue

                    df_prev_yr = df_region[df_region['Year'] == (yr - 1)].sort_values("Month")
                    df_curr_yr = df_region[df_region['Year'] == yr].sort_values("Month")

                    if len(df_prev_yr) != 12 or len(df_curr_yr) != 12:
                        continue

                    bio_key = (nuts, yr - 1)
                    if bio_key not in df_bioclim.index:
                        n_skipped_no_bioclim += 1
                        continue
                    bio_baseline = df_bioclim.loc[bio_key, BIO_STAT_COLS].to_dict()

                    window_limits = {"Q1": 3, "Q2": 6, "Q3": 9, "Q4": 12}
                    for q_label, max_m in window_limits.items():
                        weather_features = aggregate_growing_window(df_curr_yr, max_m)

                        quarter_storage[q_label].append({
                            "NUTS_ID":  nuts,
                            "Year":     yr,
                            "Model":    model,
                            "Scenario": ssp,
                            **bio_baseline,
                            **weather_features,
                            "WNV_Status": np.nan,
                        })

            if n_skipped_no_bioclim:
                print(f"  ⚠ [{model} {ssp}] Skipped {n_skipped_no_bioclim} rows with no matching bioclim baseline.")

            for q_label, records in quarter_storage.items():
                df_out = pd.DataFrame(records)
                output_path = os.path.join(output_dir, f"GCM1_Dataset_{q_label}_{model}_{ssp}_2025-2100.csv")
                df_out.to_csv(output_path, index=False)
                print(f"  -> {os.path.basename(output_path)} | Rows: {len(df_out)} | Cols: {len(df_out.columns)}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if RUN_OBS:
        run_obs(obs_csv=OBS_INPUT_CSV, bioclim_csv=OBS_BIOCLIM_CSV,
                cases_csv=WNV_CASES_CSV, output_registry=OBS_OUTPUT_REGISTRY)
    if RUN_GCM:
        run_gcm(gcm_dir=PHASE_A_DIR, bioclim_dir=PHASE_B_DIR,
                output_dir=PHASE_A_DIR, model_scenario_map=MODEL_SCENARIO_MAP)
