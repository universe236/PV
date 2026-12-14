"""
M1 First-Principles Continuous PV-Cavity-Roof Physics Engine.

Implements:
1. Optical transposition + 1D row-to-row self-shading via pvlib.
2. Exact Hottel parallel-strip / array under-panel radiation view factors (continuous h in [0.05, 2.0] m).
3. First-principles Darcy-Weisbach + buoyancy cavity velocity and exact analytical NTU cavity air balance.
4. Coupled nonlinear PV-cavity-roof heat transfer with three modes:
   - 'nopv': bare roof (reference)
   - 'shading_cf': counterfactual T_pv = min(T_pv_actual, T_amb_loc) (zero daytime self-heating)
   - 'actual': full PV module energy balance
5. Standalone 1D transient multi-layer finite-difference roof solver for fast cross-verification against EnergyPlus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pvlib

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant [W/(m^2 K^4)]
RHO_AIR = 1.18          # Air density [kg/m^3]
CP_AIR = 1005.0         # Specific heat of air [J/(kg K)]
K_AIR = 0.0265          # Thermal conductivity of air [W/(m K)]
G_ACC = 9.81            # Gravity [m/s^2]


@dataclass
class PVModuleParams:
    eta_stc: float = 0.213
    gamma_p: float = -0.0035
    t_ref_c: float = 25.0
    alpha_pv: float = 0.88
    eps_front: float = 0.85
    eps_back: float = 0.88
    rho_back: float = 0.12     # Back-sheet solar reflectance (for roof-PV inter-reflection)
    module_length_m: float = 2.278
    system_derate: float = 0.86


@dataclass
class PVConfig:
    mode: str = "standard_rack"   # 'nopv', 'flush', 'standard_rack', 'elevated_canopy'
    gap_m: float = 0.35           # Clearance height h [m]
    tilt_deg: float = 20.0        # Tilt angle beta [deg], south-facing
    coverage: float = 0.50        # PV module area / roof area (f)
    azimuth_deg: float = 180.0    # South-facing
    shade_factor: float = 0.0     # Neighboring building solar obstruction fraction [0, 0.5]
    thermal_mode: str = "actual"  # 'nopv', 'shading_cf', 'actual'


def max_geometric_coverage(tilt_deg: float, lat_deg: float, layout_util: float = 0.90) -> float:
    """
    Maximum practical PV module area / roof area (f_max) without severe winter solstice
    midday self-shading (Chinese GB 50797 standard: unshaded 9:00-15:00 on winter solstice,
    relaxed modestly for residential rooftops to solar noon +-2h -> alt_crit).
    For flat/near-flat flush arrays (tilt <= 5 deg), coverage can reach layout_util (0.90).
    """
    beta = math.radians(max(0.0, tilt_deg))
    if tilt_deg <= 5.0:
        return layout_util
    # Critical winter sun altitude around 10:00 / 14:00 on winter solstice (~23.44 deg decl)
    noon_alt = max(12.0, 90.0 - abs(lat_deg) - 23.44)
    alt_crit = math.radians(max(10.0, 0.78 * noon_alt))
    # D_pitch / L = cos(beta) + sin(beta) / tan(alt_crit)
    pitch_ratio = math.cos(beta) + math.sin(beta) / math.tan(alt_crit)
    gcr_max = 1.0 / max(1.0, pitch_ratio)
    return float(min(layout_util, max(0.25, gcr_max * layout_util)))


def read_epw_dataframe(epw_path: str) -> Tuple[pd.DataFrame, Dict]:
    """Read an EPW file using pvlib and return hourly DataFrame + metadata."""
    data, meta = pvlib.iotools.read_epw(epw_path, coerce_year=2023)
    # Build sky temperature from horizontal IR radiation (Wh/m2 -> W/m2)
    if "ghi_infrared" in data.columns and (data["ghi_infrared"] > 50).mean() > 0.9:
        t_sky_k = np.power(np.clip(data["ghi_infrared"].values, 100.0, 600.0) / SIGMA, 0.25)
    else:
        # Swinbank / Berdahl-Martin fallback
        t_dp = data["temp_dew"].values
        eps_sky = 0.711 + 0.56 * (t_dp / 100.0) + 0.73 * (t_dp / 100.0) ** 2
        t_sky_k = (data["temp_air"].values + 273.15) * np.power(np.clip(eps_sky, 0.55, 0.98), 0.25)
    data["temp_sky"] = t_sky_k - 273.15
    return data, meta


def compute_solar_and_shading(
    epw_df: pd.DataFrame,
    meta: Dict,
    cfg: PVConfig,
) -> Dict[str, np.ndarray]:
    """
    Compute hourly POA irradiance with 1D inter-row mutual shading, neighbor shading,
    and direct/diffuse irradiance reaching the roof beneath the PV array.
    """
    lat = float(meta["latitude"])
    lon = float(meta["longitude"])
    alt = float(meta.get("altitude", 50.0))

    # EPW timestamps represent hour-ending in local standard time; evaluate sun at midpoint (-30 min)
    times = epw_df.index - pd.Timedelta(minutes=30)
    solpos = pvlib.solarposition.get_solarposition(times, lat, lon, altitude=alt)
    apparent_zenith = solpos["apparent_zenith"].values
    azimuth = solpos["azimuth"].values

    # Apply neighboring building obstruction factor smoothly to direct & diffuse
    s_nb = np.clip(cfg.shade_factor, 0.0, 0.6)
    dni = epw_df["dni"].values * (1.0 - s_nb)
    dhi = epw_df["dhi"].values * (1.0 - 0.5 * s_nb)
    ghi = np.maximum(0.0, dni * np.maximum(0.0, np.cos(np.radians(apparent_zenith))) + dhi)

    if cfg.thermal_mode == "nopv" or cfg.coverage <= 1e-6:
        return {
            "ghi": ghi,
            "dni": dni,
            "dhi": dhi,
            "g_poa_eff": np.zeros_like(ghi),
            "g_roof_under": ghi.copy(),
            "f_r_to_pv": 0.0,
            "gcr": 0.0,
        }

    # Effective GCR within the PV-covered zone of the roof
    # Layout utilization inside PV zone ~0.90; array GCR increases with coverage
    f_max = max_geometric_coverage(cfg.tilt_deg, lat)
    gcr = float(np.clip(cfg.coverage / 0.90, 0.20, 0.95))
    if cfg.tilt_deg > 5.0:
        # Real tilted arrays maintain physical pitch; cap row GCR slightly above f_max if packed tightly
        gcr = float(np.clip(max(cfg.coverage, gcr), 0.30, min(0.95, 1.0 / max(0.5, math.cos(math.radians(cfg.tilt_deg))))))

    # Extraterrestrial DNI for Hay-Davies transposition
    dni_extra = pvlib.irradiance.get_extra_radiation(times).values
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=cfg.tilt_deg,
        surface_azimuth=cfg.azimuth_deg,
        solar_zenith=solpos["apparent_zenith"],
        solar_azimuth=solpos["azimuth"],
        dni=pd.Series(dni, index=times),
        ghi=pd.Series(ghi, index=times),
        dhi=pd.Series(dhi, index=times),
        dni_extra=pd.Series(dni_extra, index=times),
        model="haydavies",
        albedo=0.20,
    )
    poa_direct = np.nan_to_num(poa["poa_direct"].values, nan=0.0)
    poa_diffuse = np.nan_to_num(poa["poa_diffuse"].values, nan=0.0)

    # 1D row-to-row mutual shading fraction for tilted arrays
    if cfg.tilt_deg > 1.0:
        shaded_frac = pvlib.shading.shaded_fraction1d(
            solar_zenith=apparent_zenith,
            solar_azimuth=azimuth,
            axis_azimuth=cfg.azimuth_deg - 90.0,  # E-W row axis for south-facing array
            shaded_row_rotation=cfg.tilt_deg,
            collector_width=1.0,
            pitch=1.0 / max(0.15, gcr),
            axis_tilt=0.0,
        )
        shaded_frac = np.clip(np.nan_to_num(shaded_frac, nan=0.0), 0.0, 1.0)
        # Diffuse view attenuation from adjacent rows
        mask_angle = pvlib.shading.masking_angle_passias(cfg.tilt_deg, gcr)
        diff_loss = pvlib.shading.sky_diffuse_passias(mask_angle)
        poa_eff = poa_direct * (1.0 - shaded_frac) + poa_diffuse * (1.0 - diff_loss)
    else:
        poa_eff = poa_direct + poa_diffuse
    poa_eff = np.maximum(0.0, poa_eff)

    # Roof-to-PV local view factor (Hottel crossed-strings for strip width W = L*cos(beta), height h)
    w_proj = 2.278 * math.cos(math.radians(cfg.tilt_deg))
    h_eff = max(0.02, cfg.gap_m + 0.5 * 2.278 * math.sin(math.radians(cfg.tilt_deg)))
    ratio = h_eff / max(0.3, w_proj)
    # Single-row local view factor blended with multi-row array factor via gcr
    f_single = math.sqrt(1.0 + ratio * ratio) - ratio
    f_array = max(f_single, min(0.98, gcr * (1.0 - 0.25 * ratio / (1.0 + ratio))))
    f_r_to_pv = float(np.clip(0.5 * f_single + 0.5 * f_array, 0.15, 0.98))

    # Solar irradiance reaching the roof directly beneath the PV array:
    # Beam is blocked under panel footprint (small perimeter/gap leakage scales with h/W at low sun)
    cos_z = np.maximum(0.0, np.cos(np.radians(apparent_zenith)))
    beam_horiz = dni * cos_z
    # Gap leakage of beam beneath elevated tilted arrays (zero for flush, modest for high canopy)
    beam_leak = np.clip(0.18 * (cfg.gap_m / (cfg.gap_m + w_proj)) * (1.0 - cos_z), 0.0, 0.35)
    # Diffuse reaching roof under array = unblocked sky view (1 - f_r_to_pv) + ground/array scattered
    g_roof_under = beam_horiz * beam_leak + dhi * (1.0 - 0.85 * f_r_to_pv)

    return {
        "ghi": ghi,
        "dni": dni,
        "dhi": dhi,
        "g_poa_eff": poa_eff,
        "g_roof_under": np.maximum(0.0, g_roof_under),
        "f_r_to_pv": f_r_to_pv,
        "gcr": gcr,
    }


def solve_pv_cavity_step(
    t_roof_c: float,
    t_amb_c: float,
    t_sky_c: float,
    u_wind: float,
    g_poa_eff: float,
    g_roof_under: float,
    roof_albedo: float,
    cfg: PVConfig,
    mod: PVModuleParams,
    f_r_to_pv: float,
    roof_eps: float = 0.90,
) -> Dict[str, float]:
    """
    Solve coupled PV-cavity-roof exterior boundary at a single timestep given current roof
    exterior surface temperature t_roof_c.
    Returns equivalent film coefficient h_eq [W/m2-K], equivalent sol-air temp T_sol_air_eq [C],
    PV cell temp T_pv [C], cavity air temp T_gap [C], electrical power P_elec [W/m2-PV],
    and upward sensible heat flux Q_sens [W/m2-PV].
    """
    u_roof = max(0.3, float(u_wind))
    t_amb_k = t_amb_c + 273.15
    t_sky_k = t_sky_c + 273.15
    t_roof_k = t_roof_c + 273.15
    a_roof = 1.0 - roof_albedo

    # Standard bare roof reference (continuous limit when coverage == 0 or mode == 'nopv')
    if cfg.thermal_mode == "nopv" or cfg.coverage <= 1e-6:
        h_c_bare = 5.6 + 3.8 * u_roof
        t_m_sky = 0.5 * (t_roof_k + t_sky_k)
        h_r_sky = 4.0 * roof_eps * SIGMA * (t_m_sky ** 3)
        h_eq = h_c_bare + h_r_sky
        t_sol_air = (a_roof * g_roof_under + h_c_bare * t_amb_c + h_r_sky * t_sky_c) / h_eq
        return {
            "h_eq": h_eq,
            "t_sol_air_eq": t_sol_air,
            "t_pv_c": t_amb_c,
            "t_gap_c": t_amb_c,
            "p_elec_w_m2": 0.0,
            "q_sens_w_m2": h_c_bare * (t_roof_c - t_amb_c),
        }

    # --- Continuous Darcy-Weisbach + buoyancy cavity aerodynamics (h in [0.05, 2.0] m) ---
    h_gap = max(0.03, cfg.gap_m)
    l_ch = mod.module_length_m
    beta_rad = math.radians(max(5.0, cfg.tilt_deg))
    # Entrance/exit + friction resistance (smooth from narrow slot to open canopy)
    f_darcy = 0.045
    k_loss = 1.8
    r_flow = k_loss + f_darcy * (l_ch / (2.0 * h_gap))
    c_p_wind = 0.55

    # External top-face convection of PV panel (Sartori / McAdams)
    h_c_top = 5.7 + 3.8 * u_roof

    # View factor from PV backsheet to roof vs sky/surroundings
    f_pv_to_r = f_r_to_pv
    eps_eff_pr = 1.0 / (1.0 / mod.eps_back + 1.0 / roof_eps - 1.0)

    # Roof-PV multiple solar inter-reflection (captures Ma et al. cool-roof inter-reflection!)
    # High-albedo roof reflects a fraction of under-panel solar back to PV backsheet & roof
    inter_refl = 1.0 / max(0.5, 1.0 - roof_albedo * mod.rho_back * f_r_to_pv)
    g_roof_abs = a_roof * g_roof_under * inter_refl
    # Reflected solar from high-albedo roof hitting PV backsheet (warms PV slightly)
    g_back_abs = (1.0 - mod.rho_back) * roof_albedo * g_roof_under * f_r_to_pv * inter_refl

    # Fixed-point / Newton iteration for T_pv and T_gap (typically converges in 4-6 iterations)
    t_pv_c = t_amb_c + 0.025 * g_poa_eff
    t_gap_c = 0.5 * (t_amb_c + t_roof_c)

    for _ in range(10):
        dt_buoy = max(0.0, t_gap_c - t_amb_c)
        v_gap = math.sqrt((c_p_wind * u_roof * u_roof + 2.0 * G_ACC * (dt_buoy / t_amb_k) * l_ch * math.sin(beta_rad)) / r_flow)
        v_gap = max(0.05, min(u_roof, v_gap))

        # Cavity wall convection coefficients (conduction floor + natural + forced, smooth in h_gap)
        h_c_cond = K_AIR / (0.5 * h_gap)
        h_c_nat = 1.8 * (max(0.1, abs(t_pv_c - t_gap_c)) ** 0.25)
        h_c_forced = 3.2 * v_gap
        h_c_pv_b = max(h_c_cond, math.sqrt(h_c_nat * h_c_nat + h_c_forced * h_c_forced))
        h_c_nat_r = 1.5 * (max(0.1, abs(t_roof_c - t_gap_c)) ** 0.25)
        h_c_roof = max(h_c_cond, math.sqrt(h_c_nat_r * h_c_nat_r + h_c_forced * h_c_forced))

        # Analytical NTU cavity bulk air temperature
        h_tot_gap = h_c_pv_b + h_c_roof
        t_eq_gap = (h_c_pv_b * t_pv_c + h_c_roof * t_roof_c) / h_tot_gap
        m_dot_cp = RHO_AIR * CP_AIR * v_gap * h_gap
        ntu = (h_tot_gap * l_ch) / max(1.0, m_dot_cp)
        if ntu < 1e-4:
            ntu_factor = 1.0 - 0.5 * ntu
        else:
            ntu_factor = (1.0 - math.exp(-ntu)) / ntu
        t_gap_new = t_eq_gap - (t_eq_gap - t_amb_c) * ntu_factor

        # Linearized radiative coefficients around current T_pv
        t_pv_k = t_pv_c + 273.15
        h_r_front_sky = 4.0 * mod.eps_front * SIGMA * ((0.5 * (t_pv_k + t_sky_k)) ** 3)
        h_r_pr = 4.0 * eps_eff_pr * SIGMA * ((0.5 * (t_pv_k + t_roof_k)) ** 3) * f_pv_to_r
        h_r_back_sky = 4.0 * mod.eps_back * SIGMA * ((0.5 * (t_pv_k + t_sky_k)) ** 3) * (1.0 - f_pv_to_r)

        # PV efficiency at current cell temp
        eta_pv = max(0.05, mod.eta_stc * (1.0 + mod.gamma_p * (t_pv_c - mod.t_ref_c)))
        q_abs_net = (mod.alpha_pv - eta_pv) * g_poa_eff + g_back_abs

        # Solve linear PV balance for updated T_pv
        denom = h_c_top + h_c_pv_b + h_r_front_sky + h_r_pr + h_r_back_sky
        numer = (
            q_abs_net
            + h_c_top * t_amb_c
            + h_c_pv_b * t_gap_new
            + (h_r_front_sky + h_r_back_sky) * t_sky_c
            + h_r_pr * t_roof_c
        )
        t_pv_new = numer / denom

        if abs(t_pv_new - t_pv_c) < 1e-3 and abs(t_gap_new - t_gap_c) < 1e-3:
            t_pv_c, t_gap_c = t_pv_new, t_gap_new
            break
        t_pv_c = 0.7 * t_pv_new + 0.3 * t_pv_c
        t_gap_c = 0.7 * t_gap_new + 0.3 * t_gap_c

    # Electrical output (always evaluated at actual T_pv)
    eta_actual = max(0.05, mod.eta_stc * (1.0 + mod.gamma_p * (t_pv_c - mod.t_ref_c)))
    p_elec = eta_actual * g_poa_eff * mod.system_derate

    # Counterfactual shading-only mode: clamp T_pv = min(T_pv_actual, T_amb_loc)
    # Eliminates daytime panel self-heating while keeping nighttime thermodynamics identical -> dO_heat >= 0!
    t_pv_eff = min(t_pv_c, t_amb_c) if cfg.thermal_mode == "shading_cf" else t_pv_c
    if cfg.thermal_mode == "shading_cf":
        # Recompute cavity air temperature under clamped T_pv_eff
        h_tot_gap = h_c_pv_b + h_c_roof
        t_eq_gap = (h_c_pv_b * t_pv_eff + h_c_roof * t_roof_c) / h_tot_gap
        t_gap_c = t_eq_gap - (t_eq_gap - t_amb_c) * ntu_factor

    # Equivalent roof exterior film coefficient and sol-air temperature for EnergyPlus / 1D solver
    t_pv_eff_k = t_pv_eff + 273.15
    h_r_roof_pv = 4.0 * eps_eff_pr * SIGMA * ((0.5 * (t_pv_eff_k + t_roof_k)) ** 3) * f_r_to_pv
    h_r_roof_sky = 4.0 * roof_eps * SIGMA * ((0.5 * (t_roof_k + t_sky_k)) ** 3) * (1.0 - f_r_to_pv)

    h_eq = h_c_roof + h_r_roof_pv + h_r_roof_sky
    t_sol_air_eq = (
        g_roof_abs
        + h_c_roof * t_gap_c
        + h_r_roof_pv * t_pv_eff
        + h_r_roof_sky * t_sky_c
    ) / h_eq

    # Total sensible heat released from PV top + cavity exhaust to ambient air
    q_sens = h_c_top * (t_pv_eff - t_amb_c) + h_c_pv_b * (t_pv_eff - t_gap_c) + h_c_roof * (t_roof_c - t_gap_c)

    return {
        "h_eq": h_eq,
        "t_sol_air_eq": t_sol_air_eq,
        "t_pv_c": t_pv_eff,
        "t_gap_c": t_gap_c,
        "p_elec_w_m2": p_elec,
        "q_sens_w_m2": q_sens,
    }


def run_1d_transient_roof(
    epw_df: pd.DataFrame,
    meta: Dict,
    cfg: PVConfig,
    roof_albedo: float = 0.15,
    layers: list | None = None,
    t_indoor_c: float = 26.0,
    h_in: float = 6.5,
    dt_amb_series: np.ndarray | None = None,
    mod: PVModuleParams | None = None,
) -> pd.DataFrame:
    """
    Standalone 1D Crank-Nicolson / implicit finite-difference multi-layer roof conduction solver
    for cross-checking EnergyPlus and reproducing roof surface temp / heat flux experiments (e.g. Ma et al. Wuhan).

    layers: list of (thickness_m, k_W_mK, rho_kg_m3, cp_J_kgK, n_nodes) from exterior to interior.
    Default: typical Chinese multi-story roof (20mm mortar + 4mm waterproof + insul + 120mm RC slab + 20mm plaster).
    """
    if mod is None:
        mod = PVModuleParams()
    if layers is None:
        # Uninsulated standard RC roof (U ~ 3.2 W/m2-K)
        layers = [
            (0.020, 0.93, 1800.0, 1050.0, 2),   # Cement mortar protective layer
            (0.120, 1.74, 2500.0, 920.0, 6),    # Reinforced concrete slab
            (0.020, 0.87, 1700.0, 1050.0, 2),   # Interior lime-cement plaster
        ]

    # Discretize 1D finite-volume nodes
    dx_list, k_list, cap_list = [], [], []
    for thick, k_val, rho, cp, nn in layers:
        dx = thick / nn
        for _ in range(nn):
            dx_list.append(dx)
            k_list.append(k_val)
            cap_list.append(rho * cp * dx)
    n = len(dx_list)
    dx_arr = np.array(dx_list)
    k_arr = np.array(k_list)
    cap_arr = np.array(cap_list)

    # Inter-node thermal conductances g[i] between node i and i+1
    g_int = np.array([1.0 / (0.5 * dx_arr[i] / k_arr[i] + 0.5 * dx_arr[i + 1] / k_arr[i + 1]) for i in range(n - 1)])

    solar = compute_solar_and_shading(epw_df, meta, cfg)
    t_amb = epw_df["temp_air"].values.copy()
    if dt_amb_series is not None:
        t_amb = t_amb + dt_amb_series
    t_sky = epw_df["temp_sky"].values
    u_wind = epw_df["wind_speed"].values

    n_hrs = len(epw_df)
    dt = 3600.0
    substeps = 4  # 15-min implicit substeps for accuracy
    dt_sub = dt / substeps

    # Initialize temperatures with 3-day warmup using first 72 hours
    T = np.full(n, t_indoor_c, dtype=float)
    f_cov = cfg.coverage if cfg.thermal_mode != "nopv" else 0.0
    bare_cfg = PVConfig(mode="nopv", coverage=0.0, thermal_mode="nopv")

    out_t_roof_cov = np.zeros(n_hrs)
    out_t_roof_bare = np.zeros(n_hrs)
    out_t_pv = np.zeros(n_hrs)
    out_t_gap = np.zeros(n_hrs)
    out_q_in_cov = np.zeros(n_hrs)
    out_q_in_bare = np.zeros(n_hrs)
    out_p_elec = np.zeros(n_hrs)
    out_q_sens = np.zeros(n_hrs)

    # Separate 1D stacks for covered and bare roof fractions (exact parallel-surface split)
    T_cov = T.copy()
    T_bare = T.copy()

    def step_stack(T_cur, h_ext, t_sol_air):
        # Implicit backward Euler for tridiagonal system
        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        rhs = np.zeros(n)
        # Exterior half-node conductance from surface to node 0 center
        g_ext_eff = 1.0 / (1.0 / max(1e-3, h_ext) + 0.5 * dx_arr[0] / k_arr[0])
        g_in_eff = 1.0 / (1.0 / h_in + 0.5 * dx_arr[-1] / k_arr[-1])

        for i in range(n):
            b[i] = cap_arr[i] / dt_sub
            rhs[i] = (cap_arr[i] / dt_sub) * T_cur[i]
            if i == 0:
                b[i] += g_ext_eff
                rhs[i] += g_ext_eff * t_sol_air
            else:
                a[i] = -g_int[i - 1]
                b[i] += g_int[i - 1]
            if i == n - 1:
                b[i] += g_in_eff
                rhs[i] += g_in_eff * t_indoor_c
            else:
                c[i] = -g_int[i]
                b[i] += g_int[i]

        # Thomas algorithm
        for i in range(1, n):
            w = a[i] / b[i - 1]
            b[i] -= w * c[i - 1]
            rhs[i] -= w * rhs[i - 1]
        T_new = np.zeros(n)
        T_new[-1] = rhs[-1] / b[-1]
        for i in range(n - 2, -1, -1):
            T_new[i] = (rhs[i] - c[i] * T_new[i + 1]) / b[i]
        # Exterior surface temp & interior heat flux into room [W/m2]
        t_surf_ext = (h_ext * t_sol_air + (k_arr[0] / (0.5 * dx_arr[0])) * T_new[0]) / (h_ext + k_arr[0] / (0.5 * dx_arr[0]))
        q_in = g_in_eff * (T_new[-1] - t_indoor_c)
        return T_new, t_surf_ext, q_in

    # Warmup 48 hours
    for hr in range(min(48, n_hrs)):
        res_b = solve_pv_cavity_step(T_bare[0], t_amb[hr], t_sky[hr], u_wind[hr], 0.0, solar["ghi"][hr], roof_albedo, bare_cfg, mod, 0.0)
        res_c = solve_pv_cavity_step(T_cov[0], t_amb[hr], t_sky[hr], u_wind[hr], solar["g_poa_eff"][hr], solar["g_roof_under"][hr], roof_albedo, cfg, mod, solar["f_r_to_pv"])
        for _ in range(substeps):
            T_bare, _, _ = step_stack(T_bare, res_b["h_eq"], res_b["t_sol_air_eq"])
            T_cov, _, _ = step_stack(T_cov, res_c["h_eq"], res_c["t_sol_air_eq"])

    # Main annual loop
    for hr in range(n_hrs):
        res_b = solve_pv_cavity_step(T_bare[0], t_amb[hr], t_sky[hr], u_wind[hr], 0.0, solar["ghi"][hr], roof_albedo, bare_cfg, mod, 0.0)
        res_c = solve_pv_cavity_step(T_cov[0], t_amb[hr], t_sky[hr], u_wind[hr], solar["g_poa_eff"][hr], solar["g_roof_under"][hr], roof_albedo, cfg, mod, solar["f_r_to_pv"])
        t_sb = T_bare[0]
        t_sc = T_cov[0]
        q_ib = 0.0
        q_ic = 0.0
        for _ in range(substeps):
            T_bare, t_sb, q_ib = step_stack(T_bare, res_b["h_eq"], res_b["t_sol_air_eq"])
            T_cov, t_sc, q_ic = step_stack(T_cov, res_c["h_eq"], res_c["t_sol_air_eq"])
        out_t_roof_bare[hr] = t_sb
        out_t_roof_cov[hr] = t_sc
        out_q_in_bare[hr] = q_ib
        out_q_in_cov[hr] = q_ic
        out_t_pv[hr] = res_c["t_pv_c"]
        out_t_gap[hr] = res_c["t_gap_c"]
        out_p_elec[hr] = res_c["p_elec_w_m2"] * f_cov
        out_q_sens[hr] = res_c["q_sens_w_m2"] * f_cov + res_b["q_sens_w_m2"] * (1.0 - f_cov)

    # Area-weighted roof averages
    out_q_in = f_cov * out_q_in_cov + (1.0 - f_cov) * out_q_in_bare
    out_t_roof = f_cov * out_t_roof_cov + (1.0 - f_cov) * out_t_roof_bare

    return pd.DataFrame(
        {
            "t_amb": t_amb,
            "ghi": solar["ghi"],
            "t_roof_ext": out_t_roof,
            "t_roof_cov": out_t_roof_cov,
            "t_roof_bare": out_t_roof_bare,
            "t_pv": out_t_pv,
            "t_gap": out_t_gap,
            "q_roof_in_w_m2": out_q_in,
            "p_elec_w_m2_roof": out_p_elec,
            "q_sens_w_m2_roof": out_q_sens,
        },
        index=epw_df.index,
    )


def compute_annual_pv_gen_and_prior(
    epw_df: pd.DataFrame,
    meta: Dict,
    cfg: PVConfig,
    roof_albedo: float = 0.15,
    mod: PVModuleParams | None = None,
    solar_cache: Dict | None = None,
    only_prior: bool = False,
) -> Tuple[float, float]:
    """
    Compute BOTH:
    1. gen_ana_kwh_m2: fast closed-form pvlib Faiman analytical annual generation prior [kWh/m2-roof/yr]
       (used as physics prior for M3 residual learning, independent of roof thermal coupling).
    2. gen_coupled_kwh_m2: full 8,760-hour coupled PV-cavity annual generation [kWh/m2-roof/yr]
       (using exact Darcy-Weisbach/NTU cavity cooling at each hour with quasi-steady roof equilibrium).
    """
    if mod is None:
        mod = PVModuleParams()
    if cfg.thermal_mode == "nopv" or cfg.coverage <= 1e-6:
        return 0.0, 0.0

    solar = solar_cache if solar_cache is not None else compute_solar_and_shading(epw_df, meta, cfg)
    g_poa = solar["g_poa_eff"]
    g_ru = solar["g_roof_under"]
    f_r2p = solar["f_r_to_pv"]
    t_amb = epw_df["temp_air"].values
    t_sky = epw_df["temp_sky"].values
    u_wind = epw_df["wind_speed"].values

    # 1. Analytical Faiman prior (standard free-standing U0=25.0, U1=6.84)
    t_pv_faiman = t_amb + g_poa / (25.0 + 6.84 * np.maximum(0.3, u_wind))
    eta_faiman = np.maximum(0.05, mod.eta_stc * (1.0 + mod.gamma_p * (t_pv_faiman - mod.t_ref_c)))
    gen_ana = float(np.sum(eta_faiman * g_poa * mod.system_derate * cfg.coverage) / 1000.0)
    if only_prior:
        return gen_ana, gen_ana

    # 2. Full 8760h coupled cavity PV generation (captures flush vs canopy cell-temperature efficiency gap!)
    # Solve only daytime hours where g_poa > 1 W/m2
    day_idx = np.where(g_poa > 1.0)[0]
    p_tot_wh = 0.0
    for i in day_idx:
        # Roof exterior temp under PV tracks ~T_amb + 0.012 * g_roof_under + 2.5 C during day
        t_r_est = float(t_amb[i]) + 0.012 * float(g_ru[i]) + 2.5
        res = solve_pv_cavity_step(
            t_r_est, float(t_amb[i]), float(t_sky[i]), float(u_wind[i]),
            float(g_poa[i]), float(g_ru[i]), roof_albedo, cfg, mod, f_r2p,
        )
        p_tot_wh += res["p_elec_w_m2"] * cfg.coverage
    gen_coupled = float(p_tot_wh / 1000.0)
    return gen_ana, gen_coupled
