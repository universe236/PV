"""
M1 EnergyPlus 24.2.0 Two-Zone Building Model coupled via pyenergyplus API.

Features:
- Two-story vertical stack: TopZone (target top-floor unit, 10m x 10m x 2.9m) + BufZone (lower buffer floor).
- Roof split cleanly into Roof_PV (area = f * 100 m2) and Roof_Bare (area = (1-f) * 100 m2),
  both driven by identical first-principles OSCM exterior physics (exact zero-jump limit as f -> 0).
- Deterministic natural-ventilation window opening (actuated cleanly: open up to max_ach when
  T_in > 26 C and T_in > T_out, closed otherwise) for natural-running mode.
- Optional IdealLoads HVAC (cool=26 C, heat=18 C) for Hong Kong validation & AC robustness checks.
- Supports direct measured outdoor microclimate delta-T injection ONLY for Hong Kong measured validation.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

EP_DIR = os.environ.get("ENERGYPLUS_DIR", "")
if EP_DIR and os.path.isdir(EP_DIR) and EP_DIR not in sys.path:
    sys.path.insert(0, EP_DIR)
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pyenergyplus.api import EnergyPlusAPI  # noqa: E402

from pv_roof_physics import (  # noqa: E402
    PVConfig,
    PVModuleParams,
    compute_solar_and_shading,
    read_epw_dataframe,
    solve_pv_cavity_step,
)

# Roof thermal tiers (matching GB 50176 / JGJ 26 / JGJ 134 / JGJ 75 / GB 55015-2021)
# Each tier specifies XPS insulation thickness [m] (k = 0.030 W/m-K) on top of 120mm RC slab + 20mm mortar + 20mm plaster
ROOF_INSUL_MM = {
    0: 0.0,    # Uninsulated bare RC roof: U ~ 3.2 W/(m2 K)
    1: 20.0,   # Early code: U ~ 1.05 W/(m2 K)
    2: 50.0,   # Mid code (50-65%): U ~ 0.50 W/(m2 K)
    3: 100.0,  # Modern code (GB 55015-2021): U ~ 0.27 W/(m2 K)
}

WALL_INSUL_MM = {
    0: 0.0,    # Uninsulated 240mm brick wall: U ~ 2.0 W/(m2 K)
    1: 20.0,   # Early code: U ~ 0.90 W/(m2 K)
    2: 45.0,   # Mid code: U ~ 0.52 W/(m2 K)
    3: 80.0,   # Modern code: U ~ 0.33 W/(m2 K)
}

WIN_U_SHGC = {
    0: (5.2, 0.72),  # Single-pane old steel/aluminum window
    1: (3.2, 0.60),  # Early double-glazed
    2: (2.4, 0.50),  # Standard double-glazed
    3: (1.8, 0.42),  # Low-E modern double-glazed
}


@dataclass
class BuildingSpec:
    u_tier: int = 0                 # 0..3
    roof_albedo: float = 0.15       # 0.15 dark, 0.35 medium, 0.65 light
    ac_mode: str = "natural"        # 'natural' (no-AC/blackout) or 'hvac' (26C cool / 18C heat)
    cool_setpoint_c: float = 26.0
    heat_setpoint_c: float = 18.0
    vent_trigger_c: float = 26.0
    vent_max_ach: float = 4.0
    infiltration_ach: float = 0.5
    internal_gain_w_m2: float = 4.3
    # Optional custom roof U override (e.g., Hong Kong / Wuhan exact paper roof)
    custom_insul_mm: Optional[float] = None
    custom_concrete_mm: float = 120.0
    custom_wall_insul_mm: Optional[float] = None
    run_months: tuple = (1, 12)     # (start_month, end_month) inclusive


def _build_idf_text(spec: BuildingSpec, pv_cov_frac: float) -> str:
    """Generate clean EnergyPlus 24.2 IDF text for the 2-zone residential top-floor model."""
    ins_mm = spec.custom_insul_mm if spec.custom_insul_mm is not None else ROOF_INSUL_MM[spec.u_tier]
    w_ins_mm = spec.custom_wall_insul_mm if spec.custom_wall_insul_mm is not None else WALL_INSUL_MM[spec.u_tier]
    win_u, win_shgc = WIN_U_SHGC[spec.u_tier]
    conc_m = spec.custom_concrete_mm / 1000.0
    abs_roof = 1.0 - spec.roof_albedo

    # Roof split width along X (0..10 m); clamp strictly inside (0.01, 9.99) if both exist
    f = float(np.clip(pv_cov_frac, 0.0, 0.99))
    has_pv_surf = f > 1e-4
    has_bare_surf = (1.0 - f) > 1e-4
    x_split = 10.0 * f

    # Roof layers (exterior -> interior)
    roof_layers = ["MortarExt"]
    if ins_mm > 0.5:
        roof_layers.append("RoofXPS")
    roof_layers.extend(["RoofRC", "PlasterInt"])
    roof_const = "Construction,RoofConst," + ",".join(roof_layers) + ";"

    wall_layers = ["MortarWall"]
    if w_ins_mm > 0.5:
        wall_layers.append("WallXPS")
    wall_layers.extend(["Brick240", "PlasterInt"])
    wall_const = "Construction,WallConst," + ",".join(wall_layers) + ";"

    xps_mat = f"Material,RoofXPS,MediumSmooth,{max(0.001, ins_mm/1000.0):.4f},0.030,35,1400,0.9,0.7,0.7;" if ins_mm > 0.5 else ""
    wxps_mat = f"Material,WallXPS,MediumSmooth,{max(0.001, w_ins_mm/1000.0):.4f},0.035,30,1400,0.9,0.7,0.7;" if w_ins_mm > 0.5 else ""

    # Build roof surfaces
    roof_surfs = []
    if has_pv_surf:
        x1 = 10.0 if not has_bare_surf else x_split
        roof_surfs.append(f"""
SurfaceProperty:OtherSideConditionsModel,RoofPV_OSCM,GapConvectionRadiation;
BuildingSurface:Detailed,Roof_PV,Roof,RoofConst,TopZone,,OtherSideConditionsModel,RoofPV_OSCM,NoSun,NoWind,0,4,
  0,10,5.8,  0,0,5.8,  {x1:.4f},0,5.8,  {x1:.4f},10,5.8;
""")
    if has_bare_surf:
        x0 = 0.0 if not has_pv_surf else x_split
        roof_surfs.append(f"""
SurfaceProperty:OtherSideConditionsModel,RoofBare_OSCM,GapConvectionRadiation;
BuildingSurface:Detailed,Roof_Bare,Roof,RoofConst,TopZone,,OtherSideConditionsModel,RoofBare_OSCM,NoSun,NoWind,0,4,
  {x0:.4f},10,5.8,  {x0:.4f},0,5.8,  10,0,5.8,  10,10,5.8;
""")

    # HVAC block (only if ac_mode == 'hvac')
    hvac_block = ""
    if spec.ac_mode == "hvac":
        hvac_block = f"""
Schedule:Compact,HeatSP_Sch,Temperature,Through: 12/31,For: AllDays,Until: 24:00,{spec.heat_setpoint_c:.1f};
Schedule:Compact,CoolSP_Sch,Temperature,Through: 12/31,For: AllDays,Until: 24:00,{spec.cool_setpoint_c:.1f};
ZoneControl:Thermostat,TopTherm,TopZone,DualSPType,ThermostatSetpoint:DualSetpoint,DualSP;
ZoneControl:Thermostat,BufTherm,BufZone,DualSPType,ThermostatSetpoint:DualSetpoint,DualSP;
Schedule:Compact,DualSPType,Any Number,Through: 12/31,For: AllDays,Until: 24:00,4;
ThermostatSetpoint:DualSetpoint,DualSP,HeatSP_Sch,CoolSP_Sch;
ZoneHVAC:IdealLoadsAirSystem,
  TopIdeal,AlwaysOn,TopSupNode,,,50,13,0.015,0.009,NoLimit,,,NoLimit,,,,,ConstantSupplyHumidityRatio,,ConstantSupplyHumidityRatio,,,,NoEconomizer,None,0.7,0.65;
ZoneHVAC:IdealLoadsAirSystem,
  BufIdeal,AlwaysOn,BufSupNode,,,50,13,0.015,0.009,NoLimit,,,NoLimit,,,,,ConstantSupplyHumidityRatio,,ConstantSupplyHumidityRatio,,,,NoEconomizer,None,0.7,0.65;
ZoneHVAC:EquipmentList,TopEqList,SequentialLoad,ZoneHVAC:IdealLoadsAirSystem,TopIdeal,1,1,,;
ZoneHVAC:EquipmentList,BufEqList,SequentialLoad,ZoneHVAC:IdealLoadsAirSystem,BufIdeal,1,1,,;
ZoneHVAC:EquipmentConnections,TopZone,TopEqList,TopSupNode,,TopAirNode,TopRetNode;
ZoneHVAC:EquipmentConnections,BufZone,BufEqList,BufSupNode,,BufAirNode,BufRetNode;
"""

    # Natural ventilation block (only in natural mode: controlled by outdoor/indoor temp)
    vent_block = ""
    if spec.ac_mode == "natural":
        # Open windows when T_in > vent_trigger_c and T_in - T_out > 0.5 C (EnergyPlus native deltaT logic)
        vent_block = f"""
ZoneVentilation:DesignFlowRate,
  TopNatVent,TopZone,AlwaysOn,AirChanges/Hour,,,,{spec.vent_max_ach:.2f},Natural,0,1,1,0,0,0,{spec.vent_trigger_c:.1f},,100,,0.5,,-100,,40,,10;
ZoneVentilation:DesignFlowRate,
  BufNatVent,BufZone,AlwaysOn,AirChanges/Hour,,,,{spec.vent_max_ach:.2f},Natural,0,1,1,0,0,0,{spec.vent_trigger_c:.1f},,100,,0.5,,-100,,40,,10;
"""

    sm, em = spec.run_months
    end_days = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    ed = end_days[em]

    idf = f"""
Version,24.2;
Timestep,4;
Building,MultiStoryTopFloor,0,City,0.04,0.4,FullExterior,25,6;
GlobalGeometryRules,UpperLeftCorner,CounterClockWise,Relative;
HeatBalanceAlgorithm,ConductionTransferFunction;

SimulationControl,No,No,No,No,Yes,No,1;
RunPeriod,AnnualRun,{sm},1,2023,{em},{ed},2023,Sunday,No,No,No,Yes,Yes;

ScheduleTypeLimits,Any Number;
ScheduleTypeLimits,Fraction,0.0,1.0,Continuous;
ScheduleTypeLimits,Temperature,-50,100,Continuous;
Schedule:Compact,AlwaysOn,Fraction,Through: 12/31,For: AllDays,Until: 24:00,1.0;

Material,MortarExt,MediumRough,0.020,0.93,1800,1050,0.90,{abs_roof:.3f},{abs_roof:.3f};
Material,MortarWall,MediumRough,0.020,0.93,1800,1050,0.90,0.65,0.65;
{xps_mat}
{wxps_mat}
Material,RoofRC,MediumRough,{conc_m:.4f},1.74,2500,920,0.90,0.70,0.70;
Material,SlabRC,MediumRough,0.120,1.74,2500,920,0.90,0.70,0.70;
Material,Brick240,MediumRough,0.240,0.81,1800,1050,0.90,0.70,0.70;
Material,PlasterInt,Smooth,0.020,0.87,1700,1050,0.90,0.50,0.50;
WindowMaterial:SimpleGlazingSystem,WinGlass,{win_u:.2f},{win_shgc:.2f},0.70;

{roof_const}
{wall_const}
Construction,FloorConst,PlasterInt,SlabRC,PlasterInt;
Construction,WinConst,WinGlass;

Zone,TopZone,0,0,0,0,1,1,2.9,290;
Zone,BufZone,0,0,0,0,1,1,2.9,290;

{''.join(roof_surfs)}

BuildingSurface:Detailed,Top_Floor,Floor,FloorConst,TopZone,,Surface,Buf_Ceil,NoSun,NoWind,0,4,
  0,0,2.9,  0,10,2.9,  10,10,2.9,  10,0,2.9;
BuildingSurface:Detailed,Buf_Ceil,Ceiling,FloorConst,BufZone,,Surface,Top_Floor,NoSun,NoWind,0,4,
  0,10,2.9,  0,0,2.9,  10,0,2.9,  10,10,2.9;
BuildingSurface:Detailed,Buf_Floor,Floor,FloorConst,BufZone,,Adiabatic,,NoSun,NoWind,0,4,
  0,0,0,  0,10,0,  10,10,0,  10,0,0;

! Exterior walls (10m x 2.9m = 29 m2 each)
BuildingSurface:Detailed,Top_S,Wall,WallConst,TopZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  0,0,5.8,  0,0,2.9,  10,0,2.9,  10,0,5.8;
BuildingSurface:Detailed,Top_N,Wall,WallConst,TopZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  10,10,5.8,  10,10,2.9,  0,10,2.9,  0,10,5.8;
BuildingSurface:Detailed,Top_E,Wall,WallConst,TopZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  10,0,5.8,  10,0,2.9,  10,10,2.9,  10,10,5.8;
BuildingSurface:Detailed,Top_W,Wall,WallConst,TopZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  0,10,5.8,  0,10,2.9,  0,0,2.9,  0,0,5.8;

BuildingSurface:Detailed,Buf_S,Wall,WallConst,BufZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  0,0,2.9,  0,0,0,  10,0,0,  10,0,2.9;
BuildingSurface:Detailed,Buf_N,Wall,WallConst,BufZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  10,10,2.9,  10,10,0,  0,10,0,  0,10,2.9;
BuildingSurface:Detailed,Buf_E,Wall,WallConst,BufZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  10,0,2.9,  10,0,0,  10,10,0,  10,10,2.9;
BuildingSurface:Detailed,Buf_W,Wall,WallConst,BufZone,,Outdoors,,SunExposed,WindExposed,0.5,4,
  0,10,2.9,  0,10,0,  0,0,0,  0,0,2.9;

! Windows: South WWR=0.30 (8.7 m2), North WWR=0.20 (5.8 m2)
FenestrationSurface:Detailed,Top_Win_S,Window,WinConst,Top_S,,,,1,4,
  2.0,0,5.3,  2.0,0,3.85,  8.0,0,3.85,  8.0,0,5.3;
FenestrationSurface:Detailed,Top_Win_N,Window,WinConst,Top_N,,,,1,4,
  7.0,10,5.3,  7.0,10,3.85,  3.0,10,3.85,  3.0,10,5.3;
FenestrationSurface:Detailed,Buf_Win_S,Window,WinConst,Buf_S,,,,1,4,
  2.0,0,2.4,  2.0,0,0.95,  8.0,0,0.95,  8.0,0,2.4;
FenestrationSurface:Detailed,Buf_Win_N,Window,WinConst,Buf_N,,,,1,4,
  7.0,10,2.4,  7.0,10,0.95,  3.0,10,0.95,  3.0,10,2.4;

! Internal heat gains (4.3 W/m2)
ElectricEquipment,TopGain,TopZone,AlwaysOn,Watts/Area,,{spec.internal_gain_w_m2:.2f},,0,0.3,0;
ElectricEquipment,BufGain,BufZone,AlwaysOn,Watts/Area,,{spec.internal_gain_w_m2:.2f},,0,0.3,0;

! Infiltration
ZoneInfiltration:DesignFlowRate,TopInf,TopZone,AlwaysOn,AirChanges/Hour,,,,{spec.infiltration_ach:.2f},1,0,0,0;
ZoneInfiltration:DesignFlowRate,BufInf,BufZone,AlwaysOn,AirChanges/Hour,,,,{spec.infiltration_ach:.2f},1,0,0,0;

{vent_block}
{hvac_block}
"""
    return idf


def run_energyplus_pv(
    epw_path: str,
    pv_cfg: PVConfig,
    bldg: BuildingSpec,
    mod: Optional[PVModuleParams] = None,
    dt_amb_series: Optional[np.ndarray] = None,
    epw_cache: Optional[tuple] = None,
    return_hourly: bool = False,
) -> Dict:
    """
    Run EnergyPlus 24.2.0 two-zone building simulation with exact continuous PV-cavity-roof physics
    via pyenergyplus OSCM actuators.

    dt_amb_series: optional 8760-length array of measured local ambient air temp shift [C]
                   (used ONLY for Hong Kong measured microclimate validation, NOT nationwide!).
    """
    if mod is None:
        mod = PVModuleParams()

    if epw_cache is not None:
        epw_df, meta = epw_cache
    else:
        epw_df, meta = read_epw_dataframe(epw_path)

    solar = compute_solar_and_shading(epw_df, meta, pv_cfg)
    t_amb_arr = epw_df["temp_air"].values.copy()
    if dt_amb_series is not None:
        t_amb_arr = t_amb_arr + dt_amb_series
    t_sky_arr = epw_df["temp_sky"].values
    u_wind_arr = epw_df["wind_speed"].values

    f_cov = pv_cfg.coverage if pv_cfg.thermal_mode != "nopv" else 0.0
    has_pv_surf = f_cov > 1e-4
    has_bare_surf = (1.0 - f_cov) > 1e-4
    bare_cfg = PVConfig(mode="nopv", coverage=0.0, thermal_mode="nopv")

    idf_text = _build_idf_text(bldg, f_cov)

    api = EnergyPlusAPI()
    state = api.state_manager.new_state()
    api.runtime.set_console_output_status(state, False)

    # Request needed output variables via API
    api.exchange.request_variable(state, "Zone Operative Temperature", "TOPZONE")
    api.exchange.request_variable(state, "Zone Mean Air Temperature", "TOPZONE")
    api.exchange.request_variable(state, "Zone Air Relative Humidity", "TOPZONE")
    if has_pv_surf:
        api.exchange.request_variable(state, "Surface Outside Face Temperature", "ROOF_PV")
        api.exchange.request_variable(state, "Surface Inside Face Conduction Heat Transfer Rate per Area", "ROOF_PV")
    if has_bare_surf:
        api.exchange.request_variable(state, "Surface Outside Face Temperature", "ROOF_BARE")
        api.exchange.request_variable(state, "Surface Inside Face Conduction Heat Transfer Rate per Area", "ROOF_BARE")
    if bldg.ac_mode == "hvac":
        api.exchange.request_variable(state, "Zone Ideal Loads Supply Air Total Cooling Energy", "TOPIDEAL")
        api.exchange.request_variable(state, "Zone Ideal Loads Supply Air Total Heating Energy", "TOPIDEAL")

    handles = {}
    records = []

    def init_handles(st):
        handles["t_op"] = api.exchange.get_variable_handle(st, "Zone Operative Temperature", "TOPZONE")
        handles["t_air"] = api.exchange.get_variable_handle(st, "Zone Mean Air Temperature", "TOPZONE")
        handles["rh"] = api.exchange.get_variable_handle(st, "Zone Air Relative Humidity", "TOPZONE")
        if has_pv_surf:
            handles["t_roof_pv"] = api.exchange.get_variable_handle(st, "Surface Outside Face Temperature", "ROOF_PV")
            handles["q_in_pv"] = api.exchange.get_variable_handle(st, "Surface Inside Face Conduction Heat Transfer Rate per Area", "ROOF_PV")
            handles["act_pv_tc"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Convection Bulk Air Temperature", "ROOFPV_OSCM")
            handles["act_pv_hc"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Convection Heat Transfer Coefficient", "ROOFPV_OSCM")
            handles["act_pv_tr"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Radiation Effective Temperature", "ROOFPV_OSCM")
            handles["act_pv_hr"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Radiation Linear Heat Transfer Coefficient", "ROOFPV_OSCM")
        if has_bare_surf:
            handles["t_roof_bare"] = api.exchange.get_variable_handle(st, "Surface Outside Face Temperature", "ROOF_BARE")
            handles["q_in_bare"] = api.exchange.get_variable_handle(st, "Surface Inside Face Conduction Heat Transfer Rate per Area", "ROOF_BARE")
            handles["act_b_tc"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Convection Bulk Air Temperature", "ROOFBARE_OSCM")
            handles["act_b_hc"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Convection Heat Transfer Coefficient", "ROOFBARE_OSCM")
            handles["act_b_tr"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Radiation Effective Temperature", "ROOFBARE_OSCM")
            handles["act_b_hr"] = api.exchange.get_actuator_handle(st, "Other Side Boundary Conditions", "Radiation Linear Heat Transfer Coefficient", "ROOFBARE_OSCM")
        if dt_amb_series is not None:
            handles["act_odb"] = api.exchange.get_actuator_handle(st, "Weather Data", "Outdoor Dry Bulb", "Environment")
        if bldg.ac_mode == "hvac":
            handles["e_cool"] = api.exchange.get_variable_handle(st, "Zone Ideal Loads Supply Air Total Cooling Energy", "TOPIDEAL")
            handles["e_heat"] = api.exchange.get_variable_handle(st, "Zone Ideal Loads Supply Air Total Heating Energy", "TOPIDEAL")
        handles["ready"] = True

    def get_hour_idx(st) -> int:
        # EnergyPlus day_of_year is 1..365, hour is 0..23
        doy = api.exchange.day_of_year(st)
        hr = api.exchange.hour(st)  # 0..23
        idx = (doy - 1) * 24 + hr
        return int(np.clip(idx, 0, len(t_amb_arr) - 1))

    # Store last step electrical & PV temp
    step_cache = {"p_elec": 0.0, "t_pv": 25.0, "q_sens": 0.0}

    def on_begin_timestep(st):
        if not api.exchange.api_data_fully_ready(st):
            return
        if not handles.get("ready"):
            init_handles(st)

        idx = get_hour_idx(st)
        ta = float(t_amb_arr[idx])
        tsky = float(t_sky_arr[idx])
        uw = float(u_wind_arr[idx])

        # Inject measured microclimate outdoor dry-bulb shift (only when provided, e.g. HK validation)
        if dt_amb_series is not None and handles.get("act_odb", -1) >= 0:
            api.exchange.set_actuator_value(st, handles["act_odb"], ta)

        if has_pv_surf:
            tr_pv = api.exchange.get_variable_value(st, handles["t_roof_pv"])
            if tr_pv < -40.0 or tr_pv > 120.0:
                tr_pv = ta
            res = solve_pv_cavity_step(
                tr_pv, ta, tsky, uw,
                float(solar["g_poa_eff"][idx]),
                float(solar["g_roof_under"][idx]),
                bldg.roof_albedo, pv_cfg, mod, solar["f_r_to_pv"],
            )
            # Split exact flux q = h_eq * (T_sol_air_eq - T_roof) cleanly onto OSCM conv + rad channels
            # Setting conv = (h_eq, T_sol_air_eq) and rad = (0, T_sol_air_eq) is algebraically exact!
            api.exchange.set_actuator_value(st, handles["act_pv_hc"], res["h_eq"])
            api.exchange.set_actuator_value(st, handles["act_pv_tc"], res["t_sol_air_eq"])
            api.exchange.set_actuator_value(st, handles["act_pv_hr"], 0.001)
            api.exchange.set_actuator_value(st, handles["act_pv_tr"], res["t_sol_air_eq"])
            step_cache["p_elec"] = res["p_elec_w_m2"] * f_cov
            step_cache["t_pv"] = res["t_pv_c"]
            step_cache["q_sens"] = res["q_sens_w_m2"] * f_cov

        if has_bare_surf:
            tr_b = api.exchange.get_variable_value(st, handles["t_roof_bare"])
            if tr_b < -40.0 or tr_b > 120.0:
                tr_b = ta
            res_b = solve_pv_cavity_step(
                tr_b, ta, tsky, uw,
                0.0, float(solar["ghi"][idx]),
                bldg.roof_albedo, bare_cfg, mod, 0.0,
            )
            api.exchange.set_actuator_value(st, handles["act_b_hc"], res_b["h_eq"])
            api.exchange.set_actuator_value(st, handles["act_b_tc"], res_b["t_sol_air_eq"])
            api.exchange.set_actuator_value(st, handles["act_b_hr"], 0.001)
            api.exchange.set_actuator_value(st, handles["act_b_tr"], res_b["t_sol_air_eq"])

    def on_end_timestep(st):
        if api.exchange.warmup_flag(st) or not handles.get("ready"):
            return
        # Record once per hour (last timestep of the hour, timestep == 4)
        if api.exchange.zone_time_step_number(st) != 4:
            # Still accumulate HVAC energy every 15-min step!
            if bldg.ac_mode == "hvac":
                step_cache["cool_acc"] = step_cache.get("cool_acc", 0.0) + api.exchange.get_variable_value(st, handles["e_cool"])
                step_cache["heat_acc"] = step_cache.get("heat_acc", 0.0) + api.exchange.get_variable_value(st, handles["e_heat"])
            return

        month = api.exchange.month(st)
        doy = api.exchange.day_of_year(st)
        hr = api.exchange.hour(st)
        t_op = api.exchange.get_variable_value(st, handles["t_op"])
        t_air = api.exchange.get_variable_value(st, handles["t_air"])
        rh = api.exchange.get_variable_value(st, handles["rh"])

        t_rpv = api.exchange.get_variable_value(st, handles["t_roof_pv"]) if has_pv_surf else 0.0
        t_rb = api.exchange.get_variable_value(st, handles["t_roof_bare"]) if has_bare_surf else 0.0
        t_roof_avg = f_cov * t_rpv + (1.0 - f_cov) * t_rb

        # Note: EnergyPlus "Surface Inside Face Conduction Heat Transfer Rate per Area" is positive INTO the zone
        q_pv = api.exchange.get_variable_value(st, handles["q_in_pv"]) if has_pv_surf else 0.0
        q_b = api.exchange.get_variable_value(st, handles["q_in_bare"]) if has_bare_surf else 0.0
        q_roof_in = f_cov * q_pv + (1.0 - f_cov) * q_b

        e_cool_j = 0.0
        e_heat_j = 0.0
        if bldg.ac_mode == "hvac":
            e_cool_j = step_cache.get("cool_acc", 0.0) + api.exchange.get_variable_value(st, handles["e_cool"])
            e_heat_j = step_cache.get("heat_acc", 0.0) + api.exchange.get_variable_value(st, handles["e_heat"])
            step_cache["cool_acc"] = 0.0
            step_cache["heat_acc"] = 0.0

        records.append((month, doy, hr, t_op, t_air, rh, t_roof_avg, t_rpv, t_rb, q_roof_in, step_cache["p_elec"], step_cache["t_pv"], e_cool_j, e_heat_j))

    api.runtime.callback_begin_zone_timestep_after_init_heat_balance(state, on_begin_timestep)
    api.runtime.callback_end_zone_timestep_after_zone_reporting(state, on_end_timestep)

    td = tempfile.mkdtemp(prefix="ep_pv_")
    try:
        idf_path = os.path.join(td, "model.idf")
        with open(idf_path, "w", encoding="utf-8") as fh:
            fh.write(idf_text)
        rc = api.runtime.run_energyplus(state, ["-w", epw_path, "-d", td, idf_path])
        api.state_manager.delete_state(state)
        if rc != 0:
            err_file = os.path.join(td, "eplusout.err")
            err_txt = open(err_file).read() if os.path.exists(err_file) else ""
            sev = "\n".join([l for l in err_txt.splitlines() if "Severe" in l or "Fatal" in l])
            raise RuntimeError(f"EnergyPlus failed (rc={rc}):\n{sev}\n---tail---\n{err_txt[-400:]}")
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)

    df = pd.DataFrame(
        records,
        columns=["month", "doy", "hour", "t_op", "t_air", "rh", "t_roof_ext", "t_roof_pv", "t_roof_bare", "q_roof_in_w_m2", "p_elec_w_m2_roof", "t_pv", "e_cool_j", "e_heat_j"],
    )

    summer = df[df["month"].isin([6, 7, 8])]
    night_s = summer[summer["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])]

    # Summary metrics (roof area = 100 m2, COP = 3.0 for electrical AC cooling)
    out = {
        "gen_kwh_m2": float(df["p_elec_w_m2_roof"].sum() / 1000.0),
        "overheat_dh_28": float(np.maximum(0.0, summer["t_op"].values - 28.0).sum()),
        "overheat_dh_26": float(np.maximum(0.0, summer["t_op"].values - 26.0).sum()),
        "overheat_dh_30": float(np.maximum(0.0, summer["t_op"].values - 30.0).sum()),
        "overheat_hr_28": float((summer["t_op"].values > 28.0).sum()),
        "overheat_hr_30": float((summer["t_op"].values > 30.0).sum()),
        "night_dh_28": float(np.maximum(0.0, night_s["t_op"].values - 28.0).sum()),
        "summer_mean_top": float(summer["t_op"].mean()) if len(summer) else float("nan"),
        "summer_peak_roof_ext": float(summer["t_roof_ext"].max()) if len(summer) else float("nan"),
        "summer_mean_q_roof_in": float(summer["q_roof_in_w_m2"].mean()) if len(summer) else float("nan"),
        "summer_pos_q_roof_kwh_m2": float(np.maximum(0.0, summer["q_roof_in_w_m2"].values).sum() / 1000.0),
        "cool_thermal_kwh_m2": float(df["e_cool_j"].sum() / (3.6e6 * 100.0)),
        "heat_thermal_kwh_m2": float(df["e_heat_j"].sum() / (3.6e6 * 100.0)),
    }
    if return_hourly:
        out["hourly"] = df
    return out
