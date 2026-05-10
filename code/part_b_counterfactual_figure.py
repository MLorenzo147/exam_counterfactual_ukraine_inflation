#!/usr/bin/env python3
"""
Part B deliverable: actual vs counterfactual Ukraine inflation figure.

Implemented specifications:
- SVAR core (shock swap): recursive identification on [policy rate, inflation]
    in UA and EA monetary blocks; UA monetary-policy structural shock is replaced
    by the ECB structural policy shock.
- SVAR extended (main structural specification): same shock-swap design with
    explicit macro controls (GDP/IP/FX) via residualization before VAR estimation.
- Baseline factor robustness: pi_cf_raw(t) = lambda_hat * F_EA(t), with
    plausibility floor/cap.
- Policy-spread factor robustness: pi_UA(t) = lambda_hat * F_EA(t) + beta_hat *
    (i_NBU(t) - i_ECB(t)), with final euro-membership policy spread set to zero.

Default behavior:
- Running the script without --estimation-mode executes all four modes:
    svar-demand-swap, svar-demand-swap-extended, baseline, with-policy-spread.

Inputs
------
- csv/outputs/data_inflation_panel_harmonized.csv
- csv/external_data/ECB interest rate.csv (optional, robustness mode)
- csv/external_data/NBU monetary operations with banks_ interest rates.csv (optional, robustness mode)
- csv/external_data/GDP Growth Ukraine.csv (optional, SVAR extended controls)
- csv/external_data/Production in industry UE.csv (optional, SVAR extended controls)
- csv/external_data/Production in industry Ukraine.csv (optional, SVAR extended controls)
- csv/external_data/uah_usd.csv (optional, SVAR extended controls)
- csv/external_data/uah_eur.csv (optional, SVAR extended controls)

Outputs
-------
- outputs_counterfactual/counterfactual_inflation_series_svar_demand_swap.csv
- outputs_counterfactual/counterfactual_inflation_series_svar_demand_swap_extended.csv
- outputs_counterfactual/counterfactual_inflation_series_baseline.csv
- outputs_counterfactual/counterfactual_inflation_series_policy_spread.csv
- outputs_counterfactual/partB_actual_vs_counterfactual_inflation_svar_demand_swap.png
- outputs_counterfactual/partB_actual_vs_counterfactual_inflation_svar_demand_swap_extended.png
- outputs_counterfactual/partB_actual_vs_counterfactual_inflation_baseline.png
- outputs_counterfactual/partB_actual_vs_counterfactual_inflation_policy_spread.png
- outputs_counterfactual/partB_diagnostics_svar_demand_swap.txt
- outputs_counterfactual/partB_diagnostics_svar_demand_swap_extended.txt
- outputs_counterfactual/partB_diagnostics_baseline.txt
- outputs_counterfactual/partB_diagnostics_policy_spread.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def load_inflation_panel(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "TIME_PERIOD" not in df.columns or "UA" not in df.columns:
        raise ValueError("Inflation panel must contain TIME_PERIOD and UA columns.")

    df["TIME_PERIOD"] = pd.to_datetime(df["TIME_PERIOD"], errors="coerce")
    df = df.dropna(subset=["TIME_PERIOD"]).set_index("TIME_PERIOD").sort_index()

    numeric_cols = [c for c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ea_cols = [c for c in df.columns if c != "UA"]
    if not ea_cols:
        raise ValueError("No Euro Area columns found in inflation panel.")

    df["EA_COMMON"] = df[ea_cols].mean(axis=1)
    return df[["UA", "EA_COMMON"]]


def load_policy_rate_panel(ecb_rate_csv: Path, nbu_rate_csv: Path) -> pd.DataFrame:
    ecb = pd.read_csv(ecb_rate_csv)
    ecb_date_col = "DATE" if "DATE" in ecb.columns else "TIME PERIOD" if "TIME PERIOD" in ecb.columns else None
    if ecb_date_col is None:
        raise ValueError("ECB policy-rate file must contain DATE or TIME PERIOD column.")

    ecb_rate_col = next((c for c in ecb.columns if "mrr_rt" in c.lower()), None)
    if ecb_rate_col is None:
        ecb_rate_col = next((c for c in ecb.columns if "main refinancing operations" in c.lower()), None)
    if ecb_rate_col is None:
        raise ValueError("Could not find ECB main refinancing rate column.")

    ecb[ecb_date_col] = pd.to_datetime(ecb[ecb_date_col], errors="coerce")
    ecb_rate = pd.to_numeric(ecb[ecb_rate_col], errors="coerce")
    ecb_monthly = (
        pd.DataFrame({"ECB_POLICY_RATE": ecb_rate.values}, index=ecb[ecb_date_col])
        .dropna()
        .sort_index()
        .resample("MS")
        .mean()
    )

    nbu = pd.read_csv(nbu_rate_csv)
    nbu_date_col = "Date" if "Date" in nbu.columns else "DATE" if "DATE" in nbu.columns else None
    if nbu_date_col is None:
        raise ValueError("NBU policy-rate file must contain Date or DATE column.")

    nbu_rate_col = next((c for c in nbu.columns if "key policy rate" in c.lower()), None)
    if nbu_rate_col is None:
        raise ValueError("Could not find NBU key policy rate column.")

    nbu[nbu_date_col] = pd.to_datetime(nbu[nbu_date_col], errors="coerce", dayfirst=True)
    nbu_rate = pd.to_numeric(nbu[nbu_rate_col], errors="coerce")
    nbu_monthly = (
        pd.DataFrame({"NBU_POLICY_RATE": nbu_rate.values}, index=nbu[nbu_date_col])
        .dropna()
        .sort_index()
        .resample("MS")
        .mean()
    )

    merged = pd.concat([nbu_monthly, ecb_monthly], axis=1).sort_index().ffill()
    merged = merged.dropna(subset=["NBU_POLICY_RATE", "ECB_POLICY_RATE"]).copy()
    merged["POLICY_SPREAD"] = merged["NBU_POLICY_RATE"] - merged["ECB_POLICY_RATE"]
    return merged[["NBU_POLICY_RATE", "ECB_POLICY_RATE", "POLICY_SPREAD"]]


def load_policy_rate_spread(ecb_rate_csv: Path, nbu_rate_csv: Path) -> pd.Series:
    panel = load_policy_rate_panel(ecb_rate_csv, nbu_rate_csv)
    return panel["POLICY_SPREAD"].rename("POLICY_SPREAD")


def load_world_bank_gdp_growth(gdp_csv: Path) -> pd.Series:
    gdp = pd.read_csv(gdp_csv, sep=None, engine="python")
    gdp.columns = [str(c).strip() for c in gdp.columns]

    country_col = "Country Code" if "Country Code" in gdp.columns else None
    if country_col is not None:
        ukr_row = gdp[gdp[country_col].astype(str).str.upper() == "UKR"]
        if ukr_row.empty:
            ukr_row = gdp.iloc[[0]]
    else:
        ukr_row = gdp.iloc[[0]]

    year_cols = [c for c in gdp.columns if str(c).strip().isdigit()]
    if not year_cols:
        raise ValueError("GDP file must contain year columns (e.g., 2001, 2002, ...).")

    years = [int(c) for c in year_cols]
    values = pd.to_numeric(ukr_row.iloc[0][year_cols], errors="coerce").to_numpy(dtype=float)
    annual = pd.Series(values, index=pd.to_datetime([f"{y}-01-01" for y in years])).sort_index().dropna()
    if annual.empty:
        raise ValueError("GDP file has no usable annual values for Ukraine.")

    monthly_idx = pd.date_range(
        annual.index.min(),
        annual.index.max() + pd.DateOffset(months=11),
        freq="MS",
    )
    monthly = annual.reindex(monthly_idx).ffill()
    monthly.name = "GDP_GROWTH_ANNUAL_PCT"
    return monthly


def load_industrial_production_index(ip_csv: Path, out_name: str) -> pd.Series:
    ip = pd.read_csv(ip_csv)

    # Long format (Eurostat-like): one row per date with TIME_PERIOD and OBS_VALUE.
    if "TIME_PERIOD" in ip.columns and "OBS_VALUE" in ip.columns:
        ip["TIME_PERIOD"] = pd.to_datetime(ip["TIME_PERIOD"], errors="coerce")
        ip["OBS_VALUE"] = pd.to_numeric(ip["OBS_VALUE"], errors="coerce")
        out = (
            ip[["TIME_PERIOD", "OBS_VALUE"]]
            .dropna(subset=["TIME_PERIOD", "OBS_VALUE"])
            .set_index("TIME_PERIOD")
            .sort_index()["OBS_VALUE"]
            .resample("MS")
            .mean()
        )
        out.name = out_name
        return out

    # Wide format (IMF-like): one row with monthly columns such as 2002-M01, 2002-M02, ...
    period_cols = [c for c in ip.columns if re.fullmatch(r"\d{4}-M\d{2}", str(c).strip())]
    if not period_cols:
        raise ValueError(
            "Industrial production file must be either long (TIME_PERIOD/OBS_VALUE) "
            "or wide with monthly columns like YYYY-M01."
        )

    row_candidates = ip
    if "OBS_MEASURE" in ip.columns:
        preferred = ip["OBS_MEASURE"].astype(str).str.upper().eq("OBS_VALUE")
        if preferred.any():
            row_candidates = ip.loc[preferred]

    valid_counts = row_candidates[period_cols].notna().sum(axis=1)
    best_row_idx = valid_counts.idxmax()
    best_row = row_candidates.loc[best_row_idx]

    idx = pd.to_datetime([str(c).replace("-M", "-") + "-01" for c in period_cols], errors="coerce")
    vals = pd.to_numeric(best_row[period_cols], errors="coerce").to_numpy(dtype=float)
    out = (
        pd.Series(vals, index=idx)
        .dropna()
        .sort_index()
        .resample("MS")
        .mean()
    )
    out.name = out_name
    return out


def load_fx_rate_monthly(fx_csv: Path, out_name: str) -> pd.Series:
    fx = pd.read_csv(fx_csv)
    date_col = "Date" if "Date" in fx.columns else "DATE" if "DATE" in fx.columns else None
    if date_col is None:
        raise ValueError("FX file must contain Date or DATE column.")

    rate_col = next((c for c in fx.columns if "official hrivnya exchange rates" in c.lower()), None)
    if rate_col is None:
        raise ValueError("FX file must contain official hryvnia exchange-rate column.")

    unit_col = "Unit" if "Unit" in fx.columns else None
    fx[date_col] = pd.to_datetime(fx[date_col], errors="coerce", dayfirst=True)
    fx_rate = pd.to_numeric(fx[rate_col], errors="coerce")
    if unit_col is not None:
        fx_unit = pd.to_numeric(fx[unit_col], errors="coerce").replace(0.0, np.nan)
    else:
        fx_unit = pd.Series(1.0, index=fx.index)

    fx_per_unit = fx_rate / fx_unit
    out = (
        pd.DataFrame({out_name: fx_per_unit.to_numpy(dtype=float)}, index=fx[date_col])
        .dropna()
        .sort_index()
        .resample("MS")
        .mean()[out_name]
    )
    out.name = out_name
    return out


def build_macro_controls_panel(
    gdp_csv: Path,
    ip_ue_csv: Path,
    ip_ua_csv: Path,
    uah_usd_csv: Path,
    uah_eur_csv: Path,
) -> pd.DataFrame:
    gdp = load_world_bank_gdp_growth(gdp_csv)
    ip_ue = load_industrial_production_index(ip_ue_csv, out_name="IP_UE_INDEX")
    ip_ua = load_industrial_production_index(ip_ua_csv, out_name="IP_UA_INDEX")
    fx_usd = load_fx_rate_monthly(uah_usd_csv, out_name="UAH_PER_USD")
    fx_eur = load_fx_rate_monthly(uah_eur_csv, out_name="UAH_PER_EUR")

    merged = pd.concat([gdp, ip_ue, ip_ua, fx_usd, fx_eur], axis=1).sort_index()
    controls = pd.DataFrame(index=merged.index)
    controls["GDP_GROWTH_ANNUAL_PCT"] = merged["GDP_GROWTH_ANNUAL_PCT"].ffill()
    controls["IP_UE_YOY"] = 100.0 * (merged["IP_UE_INDEX"] / merged["IP_UE_INDEX"].shift(12) - 1.0)
    controls["IP_UA_YOY"] = 100.0 * (merged["IP_UA_INDEX"] / merged["IP_UA_INDEX"].shift(12) - 1.0)
    controls["FX_UAH_USD_YOY"] = 100.0 * (merged["UAH_PER_USD"] / merged["UAH_PER_USD"].shift(12) - 1.0)
    controls["FX_UAH_EUR_YOY"] = 100.0 * (merged["UAH_PER_EUR"] / merged["UAH_PER_EUR"].shift(12) - 1.0)
    return controls


def residualize_endog_with_controls(endog: pd.DataFrame, controls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not endog.index.equals(controls.index):
        raise ValueError("Residualization requires endog and controls to have identical indices.")

    x = np.column_stack([np.ones(len(controls), dtype=float), controls.to_numpy(dtype=float)])
    y = endog.to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ coef
    resid = y - fitted

    fitted_df = pd.DataFrame(fitted, index=endog.index, columns=endog.columns)
    resid_df = pd.DataFrame(resid, index=endog.index, columns=endog.columns)
    return resid_df, fitted_df


def estimation_mode_suffix(estimation_mode: str) -> str:
    if estimation_mode == "svar-demand-swap-extended":
        return "svar_demand_swap_extended"
    if estimation_mode == "svar-demand-swap":
        return "svar_demand_swap"
    if estimation_mode == "with-policy-spread":
        return "policy_spread"
    return "baseline"


def interpretation_output_path(base_path: Path | None, out_dir: Path, mode_suffix: str, run_both: bool) -> Path:
    if base_path is None:
        return out_dir / f"partB_diagnostics_{mode_suffix}.txt"
    if not run_both:
        return base_path

    ext = base_path.suffix if base_path.suffix else ".txt"
    return base_path.with_name(f"{base_path.stem}_{mode_suffix}{ext}")


def resolve_csv_path(preferred: Path, script_dir: Path, search_outputs: bool = False) -> Path:
    if preferred.exists():
        return preferred

    candidate_paths = [preferred]
    csv_roots = [script_dir / "csv", script_dir.parent / "csv"]
    for csv_root in csv_roots:
        candidate_paths.append(csv_root / preferred.name)
        candidate_paths.append(csv_root / "external_data" / preferred.name)
        if search_outputs:
            candidate_paths.append(csv_root / "outputs" / preferred.name)

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return preferred


def resolve_support_data_path(preferred: Path, script_dir: Path) -> Path:
    if preferred.exists():
        return preferred

    project_root = script_dir.parent
    csv_root = project_root / "csv"
    files_root = project_root / "files"
    candidate_paths = [
        preferred,
        files_root / preferred.name,
        csv_root / preferred.name,
        csv_root / "external_data" / preferred.name,
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return preferred


def select_var_lag_bic(endog: pd.DataFrame, max_lags: int) -> int:
    from statsmodels.tsa.api import VAR

    if max_lags < 1:
        raise ValueError("svar_max_lags must be >= 1.")
    if len(endog) < 12:
        raise ValueError("Insufficient sample for VAR estimation (need at least 12 observations).")

    max_candidate = min(max_lags, max(1, len(endog) // 4))
    try:
        selection = VAR(endog).select_order(maxlags=max_candidate)
        bic_lag = selection.selected_orders.get("bic") if hasattr(selection, "selected_orders") else None
    except ValueError:
        bic_lag = None

    if bic_lag is None or (isinstance(bic_lag, float) and not np.isfinite(bic_lag)):
        bic_lag = min(2, max_candidate)

    return int(max(1, min(max_candidate, int(bic_lag))))


def build_svar_policy_swap_counterfactual(
    data: pd.DataFrame,
    max_lags: int,
    shock_scaling: str,
    control_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    from statsmodels.tsa.api import VAR

    required = ["UA", "EA_COMMON", "NBU_POLICY_RATE", "ECB_POLICY_RATE"]
    if control_cols:
        required = required + control_cols
    svar_data = data.dropna(subset=required).copy()
    if len(svar_data) < 36:
        raise ValueError("SVAR sample is too short after merging inflation and policy rates.")

    ua_level = svar_data[["NBU_POLICY_RATE", "UA"]].copy()
    ea_level = svar_data[["ECB_POLICY_RATE", "EA_COMMON"]].copy()

    controls_enabled = bool(control_cols)
    if controls_enabled:
        controls = svar_data[control_cols].copy()
        ctrl_std = controls.std(ddof=0)
        if (ctrl_std <= 0.0).any() or ctrl_std.isna().any():
            bad_cols = ctrl_std[(ctrl_std <= 0.0) | ctrl_std.isna()].index.tolist()
            raise ValueError(f"SVAR control columns have zero/undefined variance: {bad_cols}")
        controls = (controls - controls.mean()) / ctrl_std

        ua_endog, ua_control_fitted = residualize_endog_with_controls(ua_level, controls)
        ea_endog, _ = residualize_endog_with_controls(ea_level, controls)
    else:
        ua_endog = ua_level.copy()
        ea_endog = ea_level.copy()
        ua_control_fitted = pd.DataFrame(0.0, index=ua_level.index, columns=ua_level.columns)

    ua_lag = select_var_lag_bic(ua_endog, max_lags=max_lags)
    ea_lag = select_var_lag_bic(ea_endog, max_lags=max_lags)

    ua_var = VAR(ua_endog).fit(ua_lag)
    ea_var = VAR(ea_endog).fit(ea_lag)

    ua_resid = ua_var.resid.copy()
    ea_resid = ea_var.resid.copy()
    common_idx = ua_resid.index.intersection(ea_resid.index)
    if len(common_idx) < max(24, max(ua_lag, ea_lag) + 1):
        raise ValueError("Too few overlapping structural innovations between UA and ECB SVAR blocks.")

    ua_resid = ua_resid.loc[common_idx]
    ea_resid = ea_resid.loc[common_idx]

    # Recursive (Cholesky) identification with ordering [policy_rate, inflation].
    # Shock 0 is interpreted as monetary-demand shock; shock 1 as residual inflation shock.
    b_ua = np.linalg.cholesky(ua_var.sigma_u.to_numpy(dtype=float))
    b_ea = np.linalg.cholesky(ea_var.sigma_u.to_numpy(dtype=float))

    eps_ua = np.linalg.solve(b_ua, ua_resid.to_numpy(dtype=float).T).T
    eps_ea = np.linalg.solve(b_ea, ea_resid.to_numpy(dtype=float).T).T

    eps_policy_ua = eps_ua[:, 0]
    eps_infl_ua = eps_ua[:, 1]
    eps_policy_ea = eps_ea[:, 0]

    shock_scale = 1.0
    if shock_scaling == "ua-std-ratio":
        std_ea = float(np.std(eps_policy_ea, ddof=1))
        std_ua = float(np.std(eps_policy_ua, ddof=1))
        if np.isclose(std_ea, 0.0):
            raise ValueError("ECB policy-shock standard deviation is zero; cannot apply ua-std-ratio scaling.")
        shock_scale = std_ua / std_ea
    elif shock_scaling != "none":
        raise ValueError("Unknown SVAR shock scaling. Use 'ua-std-ratio' or 'none'.")

    eps_policy_cf = shock_scale * eps_policy_ea
    eps_cf = np.column_stack([eps_policy_cf, eps_infl_ua])
    u_cf = (b_ua @ eps_cf.T).T

    innov_cf = pd.DataFrame(u_cf, index=common_idx, columns=["u_policy_cf", "u_infl_cf"])

    y_idx = ua_endog.index
    y_cf = ua_endog.copy()

    for pos in range(ua_lag, len(y_idx)):
        t = y_idx[pos]
        if t not in innov_cf.index:
            continue

        deterministic = ua_var.intercept.copy()
        for lag in range(1, ua_lag + 1):
            y_lag = y_cf.iloc[pos - lag].to_numpy(dtype=float)
            deterministic += ua_var.coefs[lag - 1] @ y_lag
        y_cf.iloc[pos] = deterministic + innov_cf.loc[t].to_numpy(dtype=float)

    y_cf_level = (y_cf + ua_control_fitted).copy()

    out = pd.DataFrame(index=y_idx)
    out["counterfactual_raw_svar_policy_swap"] = y_cf_level["UA"]
    out["counterfactual_ua_in_euro_area"] = y_cf_level["UA"]
    out["floor_applied"] = 0
    out["cap_applied"] = 0
    out["svar_eps_policy_ua"] = np.nan
    out["svar_eps_policy_ea"] = np.nan
    out["svar_eps_policy_cf"] = np.nan
    out["svar_eps_inflation_ua"] = np.nan
    out.loc[common_idx, "svar_eps_policy_ua"] = eps_policy_ua
    out.loc[common_idx, "svar_eps_policy_ea"] = eps_policy_ea
    out.loc[common_idx, "svar_eps_policy_cf"] = eps_policy_cf
    out.loc[common_idx, "svar_eps_inflation_ua"] = eps_infl_ua
    out["svar_policy_shock_replaced"] = out["svar_eps_policy_cf"].notna().astype(int)

    diagnostics: dict[str, float | int | str] = {
        "ua_var_lag": int(ua_lag),
        "ea_var_lag": int(ea_lag),
        "svar_shock_scaling": shock_scaling,
        "shock_scale_value": float(shock_scale),
        "n_replaced_shocks": int(len(common_idx)),
        "policy_shock_std_ua": float(np.std(eps_policy_ua, ddof=1)),
        "policy_shock_std_ea": float(np.std(eps_policy_ea, ddof=1)),
        "counterfactual_start": common_idx.min().strftime("%Y-%m-%d"),
        "counterfactual_end": common_idx.max().strftime("%Y-%m-%d"),
        "controls_enabled": int(controls_enabled),
        "controls_used": ", ".join(control_cols) if controls_enabled else "none",
        "svar_sample_rows": int(len(svar_data)),
    }
    return out, diagnostics


def build_counterfactual(
    data: pd.DataFrame,
    calib_start: str,
    calib_end: str,
    floor_on_positive_ea: bool,
    upper_cap_on_positive_ea: bool,
    upper_cap_multiple_ea: float,
    upper_cap_threshold_ea: float,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, float, float | None, pd.DataFrame]:
    use_policy_spread = "POLICY_SPREAD" in data.columns
    calib_required_cols = ["UA", "EA_COMMON", "POLICY_SPREAD"] if use_policy_spread else ["UA", "EA_COMMON"]
    calib = data.loc[pd.Timestamp(calib_start): pd.Timestamp(calib_end)].dropna(subset=calib_required_cols).copy()
    if calib.empty:
        raise ValueError("Calibration sample is empty. Adjust calib_start/calib_end.")

    beta_hat: float | None = None
    if upper_cap_multiple_ea <= 0.0:
        raise ValueError("upper_cap_multiple_ea must be > 0.")
    if upper_cap_threshold_ea <= 0.0:
        raise ValueError("upper_cap_threshold_ea must be > 0.")

    y_cal = calib["UA"].to_numpy(dtype=float)
    if use_policy_spread:
        # OLS through origin with spread control:
        # pi_UA = lambda * F_EA + beta * (i_NBU - i_ECB)
        x_cal = calib[["EA_COMMON", "POLICY_SPREAD"]].to_numpy(dtype=float)
        coef, *_ = np.linalg.lstsq(x_cal, y_cal, rcond=None)
        if coef.shape[0] != 2:
            raise ValueError("Could not estimate lambda and beta with policy spread control.")
        lambda_hat = float(coef[0])
        beta_hat = float(coef[1])
    else:
        x_cal = calib["EA_COMMON"].to_numpy(dtype=float)
        denom = float(np.dot(x_cal, x_cal))
        if np.isclose(denom, 0.0):
            raise ValueError("EA_COMMON is zero in calibration sample; cannot estimate lambda.")
        # Baseline OLS through origin: pi_UA = lambda * F_EA
        lambda_hat = float(np.dot(x_cal, y_cal) / denom)

    fitted_raw = (lambda_hat * data["EA_COMMON"]).rename("counterfactual_raw_lambda_ea")
    counterfactual = fitted_raw.copy().rename("counterfactual_ua_in_euro_area")

    floor_applied = pd.Series(False, index=data.index, name="floor_applied")
    positive_ea = data["EA_COMMON"] > 0.0
    if floor_on_positive_ea:
        floor_applied = positive_ea & (counterfactual < data["EA_COMMON"])
        counterfactual.loc[floor_applied] = data.loc[floor_applied, "EA_COMMON"]

    cap_applied = pd.Series(False, index=data.index, name="cap_applied")
    if upper_cap_on_positive_ea:
        # Exogenous cap is activated only in high-EA inflation episodes.
        upper_cap_value = upper_cap_multiple_ea * data["EA_COMMON"]
        high_ea = data["EA_COMMON"] > upper_cap_threshold_ea
        cap_applied = high_ea & (counterfactual > upper_cap_value)
        counterfactual.loc[cap_applied] = upper_cap_value.loc[cap_applied]

    return fitted_raw, counterfactual, floor_applied, cap_applied, lambda_hat, beta_hat, calib


def make_figure(actual: pd.Series, counterfactual: pd.Series, out_path: Path) -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    fig, ax = plt.subplots(figsize=(13, 7), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(
        actual.index,
        actual.values,
        label="Ukraine actual inflation (y/y)",
        linewidth=2.2,
        color="#1f77b4",
    )
    ax.plot(
        counterfactual.index,
        counterfactual.values,
        label="Counterfactual: Ukraine in Euro Area",
        linewidth=2.4,
        linestyle="--",
        color="#ff7f0e",
    )

    for d, lbl in [
        ("2008-09-01", "GFC"),
        ("2014-02-01", "Crimea/Donbas"),
        ("2016-01-01", "IT era"),
        ("2022-02-01", "Full-scale war"),
    ]:
        dt = pd.Timestamp(d)
        if actual.index.min() <= dt <= actual.index.max():
            ax.axvline(dt, color="#7f7f7f", linewidth=1.0, alpha=0.35)

    ax.axhline(0.0, color="black", linewidth=0.9, linestyle=":", alpha=0.8)
    ax.set_title("Ukraine Inflation: Actual vs Counterfactual Euro Area Membership", fontsize=18, pad=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Inflation (year-on-year, %)", fontsize=12)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.8, alpha=0.8)
    ax.legend(frameon=False, loc="upper right", fontsize=11)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_interpretation(
    actual: pd.Series,
    ea_common: pd.Series,
    raw_counterfactual: pd.Series,
    counterfactual: pd.Series,
    floor_applied: pd.Series,
    cap_applied: pd.Series,
    lambda_hat: float,
    beta_hat: float | None,
    calib: pd.DataFrame,
    calib_start: str,
    calib_end: str,
    upper_cap_multiple_ea: float,
    upper_cap_threshold_ea: float,
    out_path: Path,
) -> None:
    gap = (actual - counterfactual).rename("gap_actual_minus_counterfactual")
    pre = gap[gap.index < pd.Timestamp("2016-01-01")]
    post = gap[gap.index >= pd.Timestamp("2016-01-01")]

    def safe_mean(x: pd.Series) -> float:
        return float(x.mean()) if not x.empty else float("nan")

    def safe_std(x: pd.Series) -> float:
        return float(x.std()) if not x.empty else float("nan")

    msg = ""
    pre_mean = safe_mean(pre)
    post_mean = safe_mean(post)
    if np.isfinite(pre_mean) and np.isfinite(post_mean):
        if pre_mean > post_mean:
            msg = (
                "The credibility sanity check supports the expected pattern: "
                "the average actual-counterfactual gap is larger before 2016 than after 2016."
            )
        else:
            msg = (
                "The credibility sanity check is more ambiguous: "
                "the average pre-2016 gap is not larger than the post-2016 gap."
            )

    floor_count = int(floor_applied.sum())
    floor_share = float(floor_applied.mean()) if len(floor_applied) > 0 else float("nan")
    cap_count = int(cap_applied.sum())
    cap_share = float(cap_applied.mean()) if len(cap_applied) > 0 else float("nan")
    high_ea_count = int((ea_common > upper_cap_threshold_ea).sum())
    high_ea_share = float((ea_common > upper_cap_threshold_ea).mean()) if len(ea_common) > 0 else float("nan")
    min_raw = float(raw_counterfactual.min())
    max_raw = float(raw_counterfactual.max())
    min_cf = float(counterfactual.min())
    max_cf = float(counterfactual.max())
    uses_policy_spread = beta_hat is not None

    lines = [
        "Interpretation Part B - Counterfactual Ukraine in the Euro Area",
        "",
        "Method summary:",
        (
            "- Counterfactual uses baseline Ciccarelli-Mojon form: pi_cf(t) = lambda_hat * F_EA(t), "
            "with policy spread set to zero under euro membership."
        ),
        f"- lambda_hat is estimated only on a calm calibration window: {calib_start} to {calib_end}.",
    ]
    if uses_policy_spread:
        lines.append("- Estimation control included: beta_hat * (i_NBU(t) - i_ECB(t)).")
    else:
        lines.append("- Estimation mode: baseline through-origin OLS without direct policy-rate regressor.")

    lines.extend(
        [
        "- Lower plausibility bound: when F_EA(t) > 0, counterfactual is not allowed below F_EA(t).",
        (
            "- Upper plausibility bound: when F_EA(t) > "
            f"{upper_cap_threshold_ea:.2f}%, counterfactual is capped at {upper_cap_multiple_ea:.2f} x F_EA(t)."
        ),
        "",
        "Main diagnostics:",
        f"- lambda_hat (OLS through origin): {lambda_hat:.4f}",
        (
            f"- beta_hat on policy-rate spread (NBU-ECB): {beta_hat:.4f}"
            if uses_policy_spread
            else "- beta_hat on policy-rate spread (NBU-ECB): n/a (baseline mode)"
        ),
        f"- Calibration observations: {len(calib)}",
        f"- Raw counterfactual minimum: {min_raw:.3f}%",
        f"- Raw counterfactual maximum: {max_raw:.3f}%",
        f"- Final counterfactual minimum after floor: {min_cf:.3f}%",
        f"- Final counterfactual maximum after cap: {max_cf:.3f}%",
        f"- Floor applied months: {floor_count} ({100.0 * floor_share:.1f}% of sample)",
        (
            f"- High-EA months (F_EA > {upper_cap_threshold_ea:.2f}%): "
            f"{high_ea_count} ({100.0 * high_ea_share:.1f}% of sample)"
        ),
        f"- Upper cap applied months: {cap_count} ({100.0 * cap_share:.1f}% of sample)",
        f"- Mean gap (actual - counterfactual), pre-2016: {pre_mean:.3f} pp",
        f"- Std gap, pre-2016: {safe_std(pre):.3f} pp",
        f"- Mean gap (actual - counterfactual), post-2016: {post_mean:.3f} pp",
        f"- Std gap, post-2016: {safe_std(post):.3f} pp",
        "",
        "Interpretation:",
        f"- {msg}",
        (
            f"- lambda_hat = {lambda_hat:.2f} should not be interpreted as a causal multiplier. "
            "It is a structural ratio between Ukrainian inflation and the EA common factor in a stable peg period, "
            "when both series co-varied under an implicit common dollar anchor."
        ),
        (
            "- Re-estimating lambda on 2002-2007 reduces contamination by Ukraine-specific crisis shocks "
            "in coefficient calibration."
        ),
        (
            "- The floor rule avoids economically implausible large negative counterfactual inflation in years "
            "when the EA common factor is positive."
        ),
        (
            "- The upper cap is exogenous to Ukraine actual inflation and is activated only in high-EA-inflation "
            "episodes, preserving counterfactual independence while keeping crisis plausibility."
        ),
        (
            "- Choosing a cap multiple of 3.0 is a conservative convergence assumption consistent with inflation "
            "ratios observed in catch-up episodes, while avoiding implausible 5x amplification in shock years."
        ),
        (
            "- Policy rates can be used as an estimation control in robustness mode, but the final counterfactual "
            "path still imposes zero policy spread under euro membership."
            if uses_policy_spread
            else "- Policy rates are not used as direct regressors in the baseline final counterfactual equation."
        ),
    ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_interpretation_svar(
    actual: pd.Series,
    ea_common: pd.Series,
    counterfactual: pd.Series,
    diagnostics: dict[str, float | int | str],
    out_path: Path,
) -> None:
    aligned = pd.concat(
        [
            actual.rename("UA_actual"),
            ea_common.rename("EA_COMMON"),
            counterfactual.rename("UA_counterfactual"),
        ],
        axis=1,
    ).dropna()
    if aligned.empty:
        raise ValueError("No overlapping data to write SVAR interpretation.")

    gap = (aligned["UA_actual"] - aligned["UA_counterfactual"]).rename("gap_actual_minus_counterfactual")
    pre = gap[gap.index < pd.Timestamp("2016-01-01")]
    post = gap[gap.index >= pd.Timestamp("2016-01-01")]

    def safe_mean(x: pd.Series) -> float:
        return float(x.mean()) if not x.empty else float("nan")

    def safe_std(x: pd.Series) -> float:
        return float(x.std()) if not x.empty else float("nan")

    rmse = float(np.sqrt(np.mean((aligned["UA_actual"] - aligned["UA_counterfactual"]) ** 2)))
    corr = float(aligned[["UA_actual", "UA_counterfactual"]].corr().iloc[0, 1])

    lines = [
        "Interpretation Part B - SVAR Core Specification",
        "",
        "Method summary:",
        "- Core model: two bivariate SVAR blocks with recursive identification (Cholesky).",
        "- UA block variables: [NBU policy rate, UA inflation].",
        "- EA block variables: [ECB policy rate, EA common inflation factor].",
        (
            "- Structural policy-demand shock replacement: UA policy shock is replaced each month by the "
            "ECB policy shock (optionally scaled)."
        ),
        "- No ad hoc floor/cap bounds are used in the SVAR core mode.",
    ]

    if int(diagnostics.get("controls_enabled", 0)) == 1:
        lines.append(
            "- Extended controls: GDP growth, industrial production (EU and UA), and FX (UAH/USD, UAH/EUR) "
            "are included explicitly via control residualization before SVAR estimation."
        )

    lines.extend(
        [
            "",
            "Identification and estimation diagnostics:",
            f"- UA VAR lag (BIC): {diagnostics['ua_var_lag']}",
            f"- EA VAR lag (BIC): {diagnostics['ea_var_lag']}",
            f"- Shock scaling rule: {diagnostics['svar_shock_scaling']}",
            f"- Shock scaling value: {float(diagnostics['shock_scale_value']):.4f}",
            f"- Replaced shock months: {int(diagnostics['n_replaced_shocks'])}",
            f"- Counterfactual replacement window: {diagnostics['counterfactual_start']} to {diagnostics['counterfactual_end']}",
            f"- Std structural policy shock (UA): {float(diagnostics['policy_shock_std_ua']):.4f}",
            f"- Std structural policy shock (EA): {float(diagnostics['policy_shock_std_ea']):.4f}",
            f"- Controls enabled: {int(diagnostics.get('controls_enabled', 0))}",
            f"- Controls used: {diagnostics.get('controls_used', 'none')}",
            f"- SVAR usable rows after controls merge: {int(diagnostics.get('svar_sample_rows', len(aligned)))}",
            "",
            "Fit and gap diagnostics:",
            f"- RMSE(actual, counterfactual): {rmse:.3f} pp",
            f"- Correlation(actual, counterfactual): {corr:.3f}",
            f"- Mean gap (actual - counterfactual), pre-2016: {safe_mean(pre):.3f} pp",
            f"- Std gap, pre-2016: {safe_std(pre):.3f} pp",
            f"- Mean gap (actual - counterfactual), post-2016: {safe_mean(post):.3f} pp",
            f"- Std gap, post-2016: {safe_std(post):.3f} pp",
            "",
            "Interpretation:",
            (
                "- This SVAR-based counterfactual attributes part of UA inflation dynamics to structural domestic "
                "policy-demand shocks and replaces them with ECB-origin shocks under euro-membership logic."
            ),
            (
                "- Compared with the factor specification, this setup directly uses a structural time-series toolkit "
                "(SVAR) as the core identification strategy."
            ),
            (
                "- Remaining limitations are standard for recursive SVARs: ordering assumptions and potential "
                "parameter instability in crisis periods."
            ),
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    csv_root = script_dir / "csv"
    if not csv_root.exists():
        csv_root = script_dir.parent / "csv"

    external_data_dir = csv_root / "external_data"
    if not external_data_dir.exists():
        external_data_dir = csv_root

    harmonized_output_dir = csv_root / "outputs"
    if not harmonized_output_dir.exists():
        harmonized_output_dir = csv_root

    parser = argparse.ArgumentParser(description="Build Part B counterfactual inflation figure.")
    parser.add_argument(
        "--inflation-panel",
        type=Path,
        default=harmonized_output_dir / "data_inflation_panel_harmonized.csv",
        help="Harmonized inflation panel CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir.parent / "outputs_counterfactual",
        help="Output directory.",
    )
    parser.add_argument(
        "--interpretation-txt",
        type=Path,
        default=None,
        help="Optional interpretation text output path. If omitted, writes mode-specific diagnostics in output-dir.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2005-01-01",
        help="Optional sample start date.",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Optional sample end date.",
    )
    parser.add_argument(
        "--calib-start",
        type=str,
        default="2002-01-01",
        help="Calibration window start for lambda estimation (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--calib-end",
        type=str,
        default="2007-12-01",
        help="Calibration window end for lambda estimation (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--estimation-mode",
        type=str,
        choices=["svar-demand-swap", "svar-demand-swap-extended", "baseline", "with-policy-spread", "both", "all"],
        default="all",
        help=(
            "Choose SVAR core mode, SVAR extended controls mode, baseline, with-policy-spread, both "
            "(factor specs), or all modes. "
            "Default runs all modes."
        ),
    )
    parser.add_argument(
        "--ecb-rate-csv",
        type=Path,
        default=external_data_dir / "ECB interest rate.csv",
        help="ECB policy-rate CSV path (used in with-policy-spread and SVAR modes).",
    )
    parser.add_argument(
        "--nbu-rate-csv",
        type=Path,
        default=external_data_dir / "NBU monetary operations with banks_ interest rates.csv",
        help="NBU policy-rate CSV path (used in with-policy-spread and SVAR modes).",
    )
    parser.add_argument(
        "--no-floor-positive-ea",
        action="store_true",
        help="Disable the economic floor max(pi_cf_raw, EA_COMMON) when EA_COMMON>0.",
    )
    parser.add_argument(
        "--no-upper-cap",
        action="store_true",
        help="Disable the upper cap upper_cap_multiple * EA_COMMON when EA_COMMON exceeds threshold.",
    )
    parser.add_argument(
        "--upper-cap-multiple",
        type=float,
        default=3.0,
        help="Upper cap multiple kappa in pi_cf <= kappa * EA_COMMON during high-EA inflation episodes.",
    )
    parser.add_argument(
        "--upper-cap-ea-threshold",
        type=float,
        default=5.0,
        help="Absolute EA inflation threshold (in %%) that activates the upper cap.",
    )
    parser.add_argument(
        "--svar-max-lags",
        type=int,
        default=12,
        help="Maximum lag order considered by BIC for each SVAR block.",
    )
    parser.add_argument(
        "--svar-shock-scaling",
        type=str,
        choices=["ua-std-ratio", "none"],
        default="ua-std-ratio",
        help="Scale ECB structural policy shocks before replacement (ua-std-ratio or none).",
    )
    parser.add_argument(
        "--gdp-csv",
        type=Path,
        default=script_dir.parent / "csv" / "external_data" / "GDP Growth Ukraine.csv",
        help="GDP growth CSV (World Bank wide format) used in SVAR extended controls mode.",
    )
    parser.add_argument(
        "--ip-ue-csv",
        type=Path,
        default=script_dir.parent / "csv" / "external_data" / "Production in industry UE.csv",
        help="EU industrial production CSV used in SVAR extended controls mode.",
    )
    parser.add_argument(
        "--ip-ua-csv",
        type=Path,
        default=script_dir.parent / "csv" / "external_data" / "Production in industry Ukraine.csv",
        help="Ukraine industrial production CSV used in SVAR extended controls mode.",
    )
    parser.add_argument(
        "--uah-usd-csv",
        type=Path,
        default=script_dir.parent / "csv" / "external_data" / "uah_usd.csv",
        help="UAH/USD daily FX CSV used in SVAR extended controls mode.",
    )
    parser.add_argument(
        "--uah-eur-csv",
        type=Path,
        default=script_dir.parent / "csv" / "external_data" / "uah_eur.csv",
        help="UAH/EUR daily FX CSV used in SVAR extended controls mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    inflation_panel_path = resolve_csv_path(args.inflation_panel, script_dir, search_outputs=True)
    infl = load_inflation_panel(inflation_panel_path)
    base_data = infl.copy()

    start_ts = pd.Timestamp(args.start) if args.start else base_data.index.min()
    base_data = base_data.loc[start_ts:]
    if args.end:
        base_data = base_data.loc[: pd.Timestamp(args.end)]

    base_data = base_data.dropna(subset=["UA", "EA_COMMON"]).copy()
    if base_data.empty:
        raise ValueError("No overlapping non-missing sample for UA and EA_COMMON.")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.estimation_mode == "all":
        modes = ["svar-demand-swap", "svar-demand-swap-extended", "baseline", "with-policy-spread"]
    elif args.estimation_mode == "both":
        modes = ["baseline", "with-policy-spread"]
    else:
        modes = [args.estimation_mode]
    run_multiple = len(modes) > 1

    print("Part B counterfactual outputs generated.")
    for mode in modes:
        data = base_data.copy()
        mode_suffix = estimation_mode_suffix(mode)
        series_path = out_dir / f"counterfactual_inflation_series_{mode_suffix}.csv"
        fig_path = out_dir / f"partB_actual_vs_counterfactual_inflation_{mode_suffix}.png"
        interp_path = interpretation_output_path(args.interpretation_txt, out_dir, mode_suffix, run_multiple)

        if mode in {"svar-demand-swap", "svar-demand-swap-extended"}:
            ecb_rate_csv = resolve_csv_path(args.ecb_rate_csv, script_dir)
            nbu_rate_csv = resolve_csv_path(args.nbu_rate_csv, script_dir)
            policy_rates = load_policy_rate_panel(ecb_rate_csv, nbu_rate_csv)
            data = data.join(policy_rates, how="left")
            data[["NBU_POLICY_RATE", "ECB_POLICY_RATE", "POLICY_SPREAD"]] = data[
                ["NBU_POLICY_RATE", "ECB_POLICY_RATE", "POLICY_SPREAD"]
            ].ffill()

            control_cols: list[str] | None = None
            if mode == "svar-demand-swap-extended":
                gdp_csv = resolve_support_data_path(args.gdp_csv, script_dir)
                ip_ue_csv = resolve_support_data_path(args.ip_ue_csv, script_dir)
                ip_ua_csv = resolve_support_data_path(args.ip_ua_csv, script_dir)
                uah_usd_csv = resolve_support_data_path(args.uah_usd_csv, script_dir)
                uah_eur_csv = resolve_support_data_path(args.uah_eur_csv, script_dir)
                controls = build_macro_controls_panel(
                    gdp_csv=gdp_csv,
                    ip_ue_csv=ip_ue_csv,
                    ip_ua_csv=ip_ua_csv,
                    uah_usd_csv=uah_usd_csv,
                    uah_eur_csv=uah_eur_csv,
                )
                data = data.join(controls, how="left")
                control_cols = [
                    "GDP_GROWTH_ANNUAL_PCT",
                    "IP_UE_YOY",
                    "IP_UA_YOY",
                    "FX_UAH_USD_YOY",
                    "FX_UAH_EUR_YOY",
                ]

            base_required = ["UA", "EA_COMMON", "NBU_POLICY_RATE", "ECB_POLICY_RATE"]
            if control_cols:
                base_required = base_required + control_cols

            data = data.dropna(subset=base_required).copy()
            if data.empty:
                raise ValueError("SVAR mode has no overlapping data after joining inflation, policy rates, and controls.")

            svar_out, svar_diag = build_svar_policy_swap_counterfactual(
                data=data,
                max_lags=args.svar_max_lags,
                shock_scaling=args.svar_shock_scaling,
                control_cols=control_cols,
            )

            out_series = data.copy()
            out_series["counterfactual_raw_svar_policy_swap"] = svar_out[
                "counterfactual_raw_svar_policy_swap"
            ].reindex(out_series.index)
            # Keep column name used by existing interpretation/exports for compatibility.
            out_series["counterfactual_raw_lambda_ea"] = out_series["counterfactual_raw_svar_policy_swap"]
            out_series["counterfactual_ua_in_euro_area"] = svar_out["counterfactual_ua_in_euro_area"].reindex(
                out_series.index
            )
            out_series["policy_rate_spread_nbu_minus_ecb"] = out_series["POLICY_SPREAD"]
            out_series["floor_applied"] = 0
            out_series["high_ea_regime"] = 0
            out_series["cap_applied"] = 0
            out_series["svar_eps_policy_ua"] = svar_out["svar_eps_policy_ua"].reindex(out_series.index)
            out_series["svar_eps_policy_ea"] = svar_out["svar_eps_policy_ea"].reindex(out_series.index)
            out_series["svar_eps_policy_cf"] = svar_out["svar_eps_policy_cf"].reindex(out_series.index)
            out_series["svar_eps_inflation_ua"] = svar_out["svar_eps_inflation_ua"].reindex(out_series.index)
            out_series["svar_policy_shock_replaced"] = svar_out["svar_policy_shock_replaced"].reindex(
                out_series.index
            ).fillna(0).astype(int)
            if control_cols:
                for col in control_cols:
                    out_series[col] = data[col]

            out_series.to_csv(series_path, index_label="TIME_PERIOD")
            make_figure(
                actual=out_series["UA"],
                counterfactual=out_series["counterfactual_ua_in_euro_area"],
                out_path=fig_path,
            )
            write_interpretation_svar(
                actual=out_series["UA"],
                ea_common=out_series["EA_COMMON"],
                counterfactual=out_series["counterfactual_ua_in_euro_area"],
                diagnostics=svar_diag,
                out_path=interp_path,
            )

            print(f"- Mode: {mode}")
            print(f"  Figure: {fig_path}")
            print(f"  Data: {series_path}")
            print(f"  Interpretation: {interp_path}")
            print(f"  Sample: {out_series.index.min().date()} -> {out_series.index.max().date()} ({len(out_series)} rows)")
            print(f"  UA VAR lag (BIC): {svar_diag['ua_var_lag']}")
            print(f"  EA VAR lag (BIC): {svar_diag['ea_var_lag']}")
            print(f"  Shock scaling: {svar_diag['svar_shock_scaling']} ({float(svar_diag['shock_scale_value']):.4f})")
            print(f"  Replaced shocks: {int(svar_diag['n_replaced_shocks'])}")
            print(f"  Controls enabled: {int(svar_diag.get('controls_enabled', 0))}")
            print(f"  Controls used: {svar_diag.get('controls_used', 'none')}")
            continue

        if mode == "with-policy-spread":
            ecb_rate_csv = resolve_csv_path(args.ecb_rate_csv, script_dir)
            nbu_rate_csv = resolve_csv_path(args.nbu_rate_csv, script_dir)
            spread = load_policy_rate_spread(ecb_rate_csv, nbu_rate_csv)
            data = data.join(spread, how="left")
            data["POLICY_SPREAD"] = data["POLICY_SPREAD"].ffill()

        raw_cf, counterfactual, floor_applied, cap_applied, lambda_hat, beta_hat, calib = build_counterfactual(
            data=data,
            calib_start=args.calib_start,
            calib_end=args.calib_end,
            floor_on_positive_ea=not args.no_floor_positive_ea,
            upper_cap_on_positive_ea=not args.no_upper_cap,
            upper_cap_multiple_ea=args.upper_cap_multiple,
            upper_cap_threshold_ea=args.upper_cap_ea_threshold,
        )

        out_series = data.copy()
        out_series["counterfactual_raw_lambda_ea"] = raw_cf
        out_series["counterfactual_ua_in_euro_area"] = counterfactual
        if "POLICY_SPREAD" in out_series.columns:
            out_series["policy_rate_spread_nbu_minus_ecb"] = out_series["POLICY_SPREAD"]
        out_series["floor_applied"] = floor_applied.astype(int)
        out_series["high_ea_regime"] = (out_series["EA_COMMON"] > args.upper_cap_ea_threshold).astype(int)
        out_series["cap_applied"] = cap_applied.astype(int)

        out_series.to_csv(series_path, index_label="TIME_PERIOD")
        make_figure(actual=out_series["UA"], counterfactual=out_series["counterfactual_ua_in_euro_area"], out_path=fig_path)
        write_interpretation(
            actual=out_series["UA"],
            ea_common=out_series["EA_COMMON"],
            raw_counterfactual=out_series["counterfactual_raw_lambda_ea"],
            counterfactual=out_series["counterfactual_ua_in_euro_area"],
            floor_applied=out_series["floor_applied"].astype(bool),
            cap_applied=out_series["cap_applied"].astype(bool),
            lambda_hat=lambda_hat,
            beta_hat=beta_hat,
            calib=calib,
            calib_start=args.calib_start,
            calib_end=args.calib_end,
            upper_cap_multiple_ea=args.upper_cap_multiple,
            upper_cap_threshold_ea=args.upper_cap_ea_threshold,
            out_path=interp_path,
        )

        print(f"- Mode: {mode}")
        print(f"  Figure: {fig_path}")
        print(f"  Data: {series_path}")
        print(f"  Interpretation: {interp_path}")
        print(f"  Sample: {out_series.index.min().date()} -> {out_series.index.max().date()} ({len(out_series)} rows)")
        print(f"  Lambda calibration window: {args.calib_start} -> {args.calib_end} ({len(calib)} rows)")
        print(f"  Estimated lambda_hat: {lambda_hat:.6f}")
        if beta_hat is not None:
            print(f"  Estimated beta_hat (policy spread): {beta_hat:.6f}")
        print(f"  Floor applied months: {int(out_series['floor_applied'].sum())}")
        print(f"  Upper cap EA threshold: {args.upper_cap_ea_threshold:.3f}%")
        print(f"  Upper cap multiple: {args.upper_cap_multiple:.3f}")
        print(f"  Upper cap applied months: {int(out_series['cap_applied'].sum())}")


if __name__ == "__main__":
    main()
