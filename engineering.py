"""AeroPulse engineering models for the 3D twin.

Builds a physically consistent reference engine from the C-MAPSS sensor data and
writes ``twin_models.json``, which ``index.html`` uses for geometry, airflow and
disk stress. Four models run in sequence, each feeding the next:

1. Cycle analysis. Station temperatures and pressures come from the FD001
   sea-level training means. Component efficiencies, the turbine inlet temperature,
   fuel-air ratio, nozzle velocities, thrust and TSFC are derived from them with
   real-gas (temperature-dependent cp) thermodynamics.
2. Flow-path sizing. Annulus areas at each station follow from continuity
   (compressible mass-flow function) at typical design Mach numbers. The fan is
   1.55 m in tip radius (3.1 m diameter): at the recorded fan speed this gives a
   388 m/s tip speed and about 87,000 lbf of thrust, consistent with the
   "90,000 lb thrust class" stated for C-MAPSS by Saxena et al. (2008).
3. CFD: compressible, inviscid, axisymmetric through-flow. A density-weighted
   stream function is solved with linear finite elements in the core, bypass and
   intake ducts, with density iterated to convergence. Blade-row swirl, losses and
   shocks are not modelled.
4. FEA: rotating-disk stress in the last HPC stage disk, plane stress with
   variable thickness, linear finite elements, centrifugal + blade pull and
   thermal load cases kept separate so the page can superpose them live.

Each solver is checked against a closed-form solution before its results are
used; the run stops if a check fails. Run with ``uv run python engineering.py``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import spsolve

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

ROOT: Final = Path(__file__).resolve().parent
OUT_PATH: Final = ROOT / "twin_models.json"

# --------------------------------------------------------------------------------------
# Reference data: FD001 training means at sea-level static (pipeline.py twinReference),
# plus the sensors pipeline.py drops because they are constant in FD001.
# --------------------------------------------------------------------------------------

R_TO_K: Final = 1.0 / 1.8
PSI_TO_KPA: Final = 6.894757
REF: Final[dict[str, float]] = {
    "T2": 518.67,  # degR, fan inlet total temperature (s1)
    "T24": 642.68,  # degR, LPC outlet (s2)
    "T30": 1590.52,  # degR, HPC outlet (s3)
    "T50": 1408.93,  # degR, LPT outlet (s4)
    "P2": 14.62,  # psia, fan inlet total pressure (s5)
    "P15": 21.61,  # psia, bypass duct total pressure (s6)
    "P30": 553.37,  # psia, HPC outlet (s7)
    "Nf": 2388.10,  # rpm, physical fan speed (s8)
    "Nc": 9065.24,  # rpm, physical core speed (s9)
    "EPR": 1.30,  # P50 / P2 (s10)
    "BPR": 8.442,  # bypass ratio (s15)
}

P_AMB_KPA: Final = 101.325  # ISA sea-level static
R_GAS: Final = 287.05  # J/(kg K)
LHV: Final = 43.0e6  # J/kg, Jet A
ETA_BURNER: Final = 0.99
ETA_MECH: Final = 0.99
BURNER_DP: Final = 0.05  # fractional total-pressure loss
HOT_CP_FACTOR: Final = 1.03  # combustion products at f ~ 0.02 vs air

# Design choices (stated assumptions, not data)
FAN_TIP_RADIUS_M: Final = 1.55
UNIT_M: Final = FAN_TIP_RADIUS_M / 1.80  # one scene unit in metres (fan tip at 1.80 units)
FAN_HUB_UNITS: Final = 0.42
FAN_FACE_MACH: Final = 0.60
DESIGN_MACH: Final[dict[str, float]] = {
    "25": 0.50,  # core inlet behind the splitter
    "24": 0.50,  # HPC inlet
    "30": 0.30,  # HPC exit
    "4": 0.20,  # HPT nozzle inlet
    "45": 0.40,  # HPT exit
    "5": 0.45,  # LPT exit
    "13": 0.45,  # bypass duct at the outlet guide vanes
}

# Ideal-gas air, cp in kJ/(kg K) (standard tabulated values, approximate above 1000 K)
CP_TABLE_T: Final = np.array(
    [200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 900, 1000, 1100, 1200,
     1300, 1400, 1500, 1600, 1800, 2000], dtype=np.float64,
)  # fmt: skip
CP_TABLE: Final = np.array(
    [1.002, 1.003, 1.005, 1.008, 1.013, 1.020, 1.029, 1.040, 1.051, 1.063, 1.075, 1.087, 1.099,
     1.121, 1.142, 1.161, 1.179, 1.197, 1.214, 1.230, 1.248, 1.277, 1.302], dtype=np.float64,
)  # fmt: skip


@dataclass(frozen=True)
class Gas:
    """Tabulated enthalpy h(T) and entropy function phi(T) = integral cp/T dT."""

    t: FloatArray
    h: FloatArray
    phi: FloatArray

    @staticmethod
    def build(factor: float) -> Gas:
        t = np.arange(200.0, 2000.0 + 0.5, 0.5)
        cp = np.interp(t, CP_TABLE_T, CP_TABLE) * 1000.0 * factor
        h = np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(t))])
        f = cp / t
        phi = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))])
        return Gas(t, h, phi)

    def h_of(self, temp: float) -> float:
        return float(np.interp(temp, self.t, self.h))

    def phi_of(self, temp: float) -> float:
        return float(np.interp(temp, self.t, self.phi))

    def t_from_h(self, h: float) -> float:
        return float(np.interp(h, self.h, self.t))

    def t_from_phi(self, phi: float) -> float:
        return float(np.interp(phi, self.phi, self.t))

    def cp_of(self, temp: float) -> float:
        dt = 1.0
        return (self.h_of(temp + dt) - self.h_of(temp - dt)) / (2 * dt)


AIR: Final = Gas.build(1.0)
HOT: Final = Gas.build(HOT_CP_FACTOR)


def mass_flow_function(mach: float, gamma: float) -> float:
    """m_dot * sqrt(R T_t) / (A P_t) for isentropic flow."""
    return float(
        math.sqrt(gamma)
        * mach
        * (1 + 0.5 * (gamma - 1) * mach * mach) ** (-(gamma + 1) / (2 * (gamma - 1)))
    )


def area_for(mdot: float, t_t: float, p_t_kpa: float, mach: float, gamma: float) -> float:
    """Annulus area (m^2) that passes mdot at the given total state and Mach number."""
    return mdot * math.sqrt(R_GAS * t_t) / (p_t_kpa * 1000.0 * mass_flow_function(mach, gamma))


def nozzle_exit(gas: Gas, t_t: float, p_t: float, p_amb: float) -> tuple[float, float, float]:
    """Isentropic expansion to ambient (unchoked check). Returns (V, T_static, Mach)."""
    phi_e = gas.phi_of(t_t) - R_GAS * math.log(p_t / p_amb)
    t_e = gas.t_from_phi(phi_e)
    v = math.sqrt(2.0 * (gas.h_of(t_t) - gas.h_of(t_e)))
    cp = gas.cp_of(t_e)
    gamma = cp / (cp - R_GAS)
    return v, t_e, v / math.sqrt(gamma * R_GAS * t_e)


# --------------------------------------------------------------------------------------
# 1. Cycle analysis
# --------------------------------------------------------------------------------------


def cycle_analysis() -> dict[str, Any]:
    t2 = REF["T2"] * R_TO_K
    t24 = REF["T24"] * R_TO_K
    t30 = REF["T30"] * R_TO_K
    t50 = REF["T50"] * R_TO_K
    p2 = REF["P2"] * PSI_TO_KPA
    p13 = REF["P15"] * PSI_TO_KPA
    p30 = REF["P30"] * PSI_TO_KPA
    p50 = REF["EPR"] * p2
    bpr = REF["BPR"]

    # Polytropic efficiency of the whole compression system, from T and P alone.
    e_c = R_GAS * math.log(p30 / p2) / (AIR.phi_of(t30) - AIR.phi_of(t2))
    # Same polytropic efficiency splits the pressure rise between fan/booster and HPC.
    p24 = p2 * math.exp(e_c * (AIR.phi_of(t24) - AIR.phi_of(t2)) / R_GAS)
    t13 = AIR.t_from_phi(AIR.phi_of(t2) + R_GAS * math.log(p13 / p2) / e_c)
    t30s = AIR.t_from_phi(AIR.phi_of(t24) + R_GAS * math.log(p30 / p24))
    eta_hpc = (AIR.h_of(t30s) - AIR.h_of(t24)) / (AIR.h_of(t30) - AIR.h_of(t24))
    t13s = AIR.t_from_phi(AIR.phi_of(t2) + R_GAS * math.log(p13 / p2))
    eta_fan = (AIR.h_of(t13s) - AIR.h_of(t2)) / (AIR.h_of(t13) - AIR.h_of(t2))

    w_hpc = AIR.h_of(t30) - AIR.h_of(t24)  # J per kg of core air
    w_lp = (1 + bpr) * (AIR.h_of(t13) - AIR.h_of(t2)) + (AIR.h_of(t24) - AIR.h_of(t13))

    f = 0.02
    t4 = t45 = 0.0
    for _ in range(30):  # fixed point on fuel-air ratio
        h45 = HOT.h_of(t50) + w_lp / ((1 + f) * ETA_MECH)
        t45 = HOT.t_from_h(h45)
        t4 = HOT.t_from_h(h45 + w_hpc / ((1 + f) * ETA_MECH))
        f_new = (HOT.h_of(t4) - AIR.h_of(t30)) / (ETA_BURNER * LHV - HOT.h_of(t4))
        if abs(f_new - f) < 1e-10:
            f = f_new
            break
        f = f_new
    p4 = p30 * (1 - BURNER_DP)
    e_t = (HOT.phi_of(t4) - HOT.phi_of(t50)) / (R_GAS * math.log(p4 / p50))
    p45 = p4 * math.exp(-(HOT.phi_of(t4) - HOT.phi_of(t45)) / (e_t * R_GAS))

    # Mass flow from the fan face at the design Mach number
    a_face = math.pi * (FAN_TIP_RADIUS_M**2 - (FAN_HUB_UNITS * UNIT_M) ** 2)
    mdot = area_for(1.0, t2, p2, FAN_FACE_MACH, 1.4) ** -1 * a_face
    mdot_core = mdot / (1 + bpr)
    mdot_bypass = mdot - mdot_core

    v19, t19, m19 = nozzle_exit(AIR, t13, p13, P_AMB_KPA)
    v9, t9, m9 = nozzle_exit(HOT, t50, p50, P_AMB_KPA)
    thrust = mdot_bypass * v19 + mdot_core * (1 + f) * v9
    fuel = mdot_core * f
    omega_fan = REF["Nf"] * 2 * math.pi / 60

    checks = {
        "compressorPolytropicEfficiency": (e_c, 0.85, 0.95),
        "turbinePolytropicEfficiency": (e_t, 0.80, 0.95),
        "turbineInletTemperatureK": (t4, 1300.0, 1900.0),
        "fuelAirRatio": (f, 0.012, 0.035),
        "bypassNozzleMach": (m19, 0.3, 0.99),
        "coreNozzleMach": (m9, 0.3, 0.99),
    }
    for name, (value, lo, hi) in checks.items():
        assert lo <= value <= hi, f"cycle check failed: {name}={value:.4f} outside [{lo}, {hi}]"

    stations = {
        "2": {"name": "Fan inlet", "T": t2, "P": p2, "source": "data (s1, s5)"},
        "13": {"name": "Fan exit, bypass", "T": t13, "P": p13, "source": "P data (s6); T derived"},
        "24": {
            "name": "LPC exit / HPC inlet",
            "T": t24,
            "P": p24,
            "source": "T data (s2); P derived",
        },
        "30": {"name": "HPC exit", "T": t30, "P": p30, "source": "data (s3, s7)"},
        "4": {"name": "HPT inlet", "T": t4, "P": p4, "source": "derived (energy balance)"},
        "45": {"name": "HPT exit / LPT inlet", "T": t45, "P": p45, "source": "derived"},
        "5": {"name": "LPT exit", "T": t50, "P": p50, "source": "T data (s4); P from EPR (s10)"},
    }
    return {
        "stations": stations,
        "e_c": e_c,
        "e_t": e_t,
        "eta_hpc": eta_hpc,
        "eta_fan": eta_fan,
        "f": f,
        "w_hpc": w_hpc,
        "w_lp": w_lp,
        "mdot": mdot,
        "mdot_core": mdot_core,
        "mdot_bypass": mdot_bypass,
        "v19": v19,
        "t19": t19,
        "m19": m19,
        "v9": v9,
        "t9": t9,
        "m9": m9,
        "thrust": thrust,
        "fuel": fuel,
        "tsfc": fuel / thrust,
        "fan_tip_speed": omega_fan * FAN_TIP_RADIUS_M,
        "fan_face_area": a_face,
    }


# --------------------------------------------------------------------------------------
# 2. Flow-path sizing
# --------------------------------------------------------------------------------------


def size_flowpath(cyc: dict[str, Any]) -> dict[str, Any]:
    st = cyc["stations"]
    mc, mb, f = cyc["mdot_core"], cyc["mdot_bypass"], cyc["f"]
    u = UNIT_M

    def area_units(mdot: float, key: str, mach: float, gamma: float) -> float:
        return area_for(mdot, st[key]["T"], st[key]["P"], mach, gamma) / (u * u)

    def outer_from(area: float, inner: float) -> float:
        return math.sqrt(area / math.pi + inner * inner)

    def annulus_at_mean(area: float, mean: float) -> tuple[float, float]:
        h = area / (2 * math.pi * mean)
        return mean - h / 2, mean + h / 2

    hot = 1.33
    a25 = area_units(mc, "13", DESIGN_MACH["25"], 1.4)
    a24 = area_units(mc, "24", DESIGN_MACH["24"], 1.4)
    a30 = area_units(mc, "30", DESIGN_MACH["30"], 1.4)
    a4 = area_units(mc * (1 + f), "4", DESIGN_MACH["4"], hot)
    a45 = area_units(mc * (1 + f), "45", DESIGN_MACH["45"], hot)
    a5 = area_units(mc * (1 + f), "5", DESIGN_MACH["5"], hot)
    a13 = area_units(mb, "13", DESIGN_MACH["13"], 1.4)
    # Nozzle exits: area from the exit Mach number reached by expanding to ambient
    a9 = (
        mc * (1 + f) * math.sqrt(R_GAS * st["5"]["T"])
        / (st["5"]["P"] * 1000 * mass_flow_function(cyc["m9"], hot))
        / (u * u)
    )  # fmt: skip
    a19 = (
        mb * math.sqrt(R_GAS * st["13"]["T"])
        / (st["13"]["P"] * 1000 * mass_flow_function(cyc["m19"], 1.4))
        / (u * u)
    )  # fmt: skip

    hub25, cas25 = 0.48, outer_from(a25, 0.48)
    hub24, cas24 = annulus_at_mean(a24, 0.52)
    hub30, cas30 = annulus_at_mean(a30, 0.52)
    hub4, cas4 = annulus_at_mean(a4, 0.55)
    hub45, cas45 = annulus_at_mean(a45, 0.58)
    hub5, cas5 = 0.50, outer_from(a5, 0.50)
    plug9, cas9 = 0.30, outer_from(a9, 0.30)
    byp_in13, byp_out13 = 0.745, outer_from(a13, 0.745)
    byp_in19, byp_out19 = 1.00, outer_from(a19, 1.00)

    y = {
        "nose": -4.45, "fanLE": -3.62, "fanTE": -3.25, "splitter": -2.95, "boosterLE": -2.85,
        "boosterTE": -2.2, "hpcLE": -1.7, "hpcTE": 0.0, "combIn": 0.12, "combOut": 0.72,
        "hptLE": 0.8, "hptTE": 1.15, "lptLE": 1.4, "lptTE": 2.6, "coreExit": 3.5, "plugTip": 4.3,
        "ogv": -2.6, "bypassExit": 1.2,
    }  # fmt: skip
    curves: dict[str, list[tuple[float, float]]] = {
        "coreHub": [
            (y["splitter"], hub25),
            (-2.55, 0.485),
            (y["boosterTE"], 0.47),
            (-1.95, 0.445),
            (y["hpcLE"], hub24),
            (-0.85, 0.5 * (hub24 + hub30) - 0.004),
            (y["hpcTE"], hub30),
            (0.12, 0.44),
            (0.45, 0.41),
            (y["combOut"], 0.47),
            (y["hptLE"], hub4),
            (y["hptTE"], hub45),
            (y["lptLE"], 0.515),
            (2.0, 0.505),
            (y["lptTE"], hub5),
            (3.0, 0.43),
            (y["coreExit"], plug9),
        ],
        "coreCasing": [
            (y["splitter"], cas25),
            (-2.55, cas25 - 0.005),
            (y["boosterTE"], cas25 - 0.02),
            (-1.95, 0.5 * (cas25 + cas24) - 0.03),
            (y["hpcLE"], cas24),
            (-0.85, 0.5 * (cas24 + cas30) + 0.004),
            (y["hpcTE"], cas30),
            (0.12, 0.6),
            (0.45, 0.71),
            (y["combOut"], 0.64),
            (y["hptLE"], cas4),
            (y["hptTE"], cas45),
            (y["lptLE"], 0.69),
            (2.0, 0.5 * (0.69 + cas5) + 0.01),
            (y["lptTE"], cas5),
            (3.0, 0.5 * (cas5 + cas9) + 0.03),
            (y["coreExit"], cas9),
        ],
        "bypassInner": [
            (y["splitter"], 0.735),
            (y["ogv"], byp_in13),
            (-1.6, 0.93),
            (-0.6, 1.02),
            (0.5, 1.03),
            (y["bypassExit"], byp_in19),
        ],
        "bypassOuter": [
            (y["fanTE"] + 0.05, 1.80),
            (y["splitter"], 1.78),
            (y["ogv"], byp_out13),
            (-1.0, 0.5 * (byp_out13 + byp_out19) + 0.02),
            (0.4, byp_out19 + 0.02),
            (y["bypassExit"], byp_out19),
        ],
        "intakeHub": [
            (y["nose"] + 0.1, 0.0),
            (-4.2, 0.16),
            (-4.0, 0.29),
            (-3.8, 0.38),
            (y["fanLE"], 0.42),
        ],
        "intakeCasing": [
            (-4.35, 1.73),
            (-4.1, 1.765),
            (-3.85, 1.79),
            (y["fanLE"], 1.81),
        ],
    }
    return {
        "stationsY": y,
        "areasUnits2": {
            "25": a25,
            "24": a24,
            "30": a30,
            "4": a4,
            "45": a45,
            "5": a5,
            "9": a9,
            "13": a13,
            "19": a19,
        },
        "curves": curves,
        "radii": {
            "hpcExitHub": hub30,
            "hpcExitTip": cas30,
            "hpcInletHub": hub24,
            "hpcInletTip": cas24,
            "bypassExitOuter": byp_out19,
            "coreExitOuter": cas9,
        },
    }


def with_buffer(points: list[tuple[float, float]], length: float) -> list[tuple[float, float]]:
    """Extend a duct wall with a straight section so the outflow boundary sits in parallel
    flow; the natural boundary condition there then matches the physics."""
    end_y, end_r = max(points)
    return [*points, (end_y + 0.5 * length, end_r), (end_y + length, end_r)]


def curve(points: list[tuple[float, float]]) -> PchipInterpolator:
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    order = np.argsort(xs)
    return PchipInterpolator(xs[order], ys[order], extrapolate=True)


# --------------------------------------------------------------------------------------
# 3. CFD: compressible axisymmetric through-flow (P1 finite elements)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Channel:
    name: str
    y0: float
    y1: float
    hub: PchipInterpolator
    casing: PchipInterpolator
    mdot: float
    # total temperature (K), total pressure (kPa) and gamma as functions of y (units)
    stations: list[tuple[float, float, float, float]]  # (y, Tt, Pt, gamma)


def total_state(ch: Channel, y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    ys = np.array([s[0] for s in ch.stations])
    tt = np.interp(y, ys, np.array([s[1] for s in ch.stations]))
    pt = np.exp(np.interp(y, ys, np.log(np.array([s[2] for s in ch.stations]))))
    gam = np.interp(y, ys, np.array([s[3] for s in ch.stations]))
    return tt, pt, gam


@dataclass
class Mesh:
    y: FloatArray  # node axial coordinate (units)
    r: FloatArray  # node radius (units)
    tri: IntArray  # (n_tri, 3)
    n_xi: int
    n_eta: int


def channel_mesh(ch: Channel, n_xi: int, n_eta: int) -> Mesh:
    ys = np.linspace(ch.y0, ch.y1, n_xi)
    eta = np.linspace(0.0, 1.0, n_eta)
    rh = np.asarray(ch.hub(ys), dtype=np.float64)
    rc = np.asarray(ch.casing(ys), dtype=np.float64)
    assert np.all(rc - rh > 1e-3), f"{ch.name}: casing must stay outside the hub"
    yy = np.repeat(ys, n_eta)
    rr = (rh[:, None] + eta[None, :] * (rc - rh)[:, None]).ravel()
    tris: list[tuple[int, int, int]] = []
    for i in range(n_xi - 1):
        for j in range(n_eta - 1):
            a = i * n_eta + j
            b = a + n_eta
            tris.append((a, b, b + 1))
            tris.append((a, b + 1, a + 1))
    return Mesh(yy, rr, np.array(tris, dtype=np.int64), n_xi, n_eta)


def p1_gradients(mesh: Mesh) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per triangle: area (m^2) and shape-function gradients d/dy, d/dr (1/m)."""
    y = mesh.y[mesh.tri] * UNIT_M
    r = mesh.r[mesh.tri] * UNIT_M
    by = np.stack([r[:, 1] - r[:, 2], r[:, 2] - r[:, 0], r[:, 0] - r[:, 1]], axis=1)
    br = np.stack([y[:, 2] - y[:, 1], y[:, 0] - y[:, 2], y[:, 1] - y[:, 0]], axis=1)
    det = y[:, 0] * by[:, 0] + y[:, 1] * by[:, 1] + y[:, 2] * by[:, 2]
    area = 0.5 * np.abs(det)
    return area, by / det[:, None], br / det[:, None]


def solve_stream_function(mesh: Mesh, k: FloatArray) -> FloatArray:
    """div(k grad psi) = 0, psi = 0 on the hub, 1 on the casing, natural BC in/out."""
    area, gy, gr = p1_gradients(mesh)
    n = len(mesh.y)
    ke = (
        k[:, None, None]
        * area[:, None, None]
        * (gy[:, :, None] * gy[:, None, :] + gr[:, :, None] * gr[:, None, :])
    )
    rows = np.repeat(mesh.tri, 3, axis=1).ravel()
    cols = np.tile(mesh.tri, (1, 3)).ravel()
    kmat = sparse.csr_matrix((ke.ravel(), (rows, cols)), shape=(n, n))
    eta_idx = np.arange(n) % mesh.n_eta
    psi = np.zeros(n)
    psi[eta_idx == mesh.n_eta - 1] = 1.0
    fixed = (eta_idx == 0) | (eta_idx == mesh.n_eta - 1)
    free = ~fixed
    rhs = -kmat[free][:, fixed] @ psi[fixed]
    psi[free] = spsolve(kmat[free][:, free].tocsc(), rhs)
    return psi


@dataclass
class FlowResult:
    mesh: Mesh
    psi: FloatArray
    vy: FloatArray  # per triangle, m/s
    vr: FloatArray
    rho: FloatArray  # static density per triangle
    t_static: FloatArray
    mach: FloatArray
    iterations: int
    density_change: float


def throughflow(ch: Channel, n_xi: int, n_eta: int, rho_const: float | None = None) -> FlowResult:
    mesh = channel_mesh(ch, n_xi, n_eta)
    cy = mesh.y[mesh.tri].mean(axis=1)
    cr = mesh.r[mesh.tri].mean(axis=1) * UNIT_M
    tt, pt, gam = total_state(ch, cy)
    rho_t = pt * 1000.0 / (R_GAS * tt)
    rho = np.full_like(rho_t, rho_const) if rho_const is not None else rho_t.copy()
    q = ch.mdot / (2 * math.pi)
    _, gy, gr = p1_gradients(mesh)
    change = 1.0
    it = 0
    psi = np.zeros(len(mesh.y))
    vy = vr = t_s = mach = np.zeros_like(rho)
    for step in range(1, 200):
        it = step
        psi = solve_stream_function(mesh, 1.0 / (rho * cr))
        dpsi_dy = (gy * psi[mesh.tri]).sum(axis=1) * q
        dpsi_dr = (gr * psi[mesh.tri]).sum(axis=1) * q
        vy = dpsi_dr / (rho * cr)
        vr = -dpsi_dy / (rho * cr)
        v2 = vy * vy + vr * vr
        cp = gam * R_GAS / (gam - 1)
        t_s = tt - v2 / (2 * cp)
        mach = np.sqrt(v2 / (gam * R_GAS * t_s))
        if rho_const is not None:
            change = 0.0
            break
        # Guard the intermediate iterates; the converged state is checked for Mach < 0.95.
        rho_new = rho_t * (np.maximum(t_s, 0.6 * tt) / tt) ** (1.0 / (gam - 1))
        change = float(np.max(np.abs(rho_new - rho) / rho))
        rho = 0.5 * rho + 0.5 * rho_new  # under-relaxed density update
        if change < 1e-6:
            break
    assert change < 1e-4, f"{ch.name}: density iteration did not converge ({change:.2e})"
    return FlowResult(mesh, psi, vy, vr, rho, t_s, mach, it, change)


def node_values(res: FlowResult, cell_values: FloatArray) -> FloatArray:
    n = len(res.mesh.y)
    acc = np.zeros(n)
    cnt = np.zeros(n)
    for c in range(3):
        np.add.at(acc, res.mesh.tri[:, c], cell_values)
        np.add.at(cnt, res.mesh.tri[:, c], 1.0)
    out: FloatArray = acc / np.maximum(cnt, 1.0)
    return out


def streamlines(res: FlowResult, levels: list[float], samples: int) -> list[dict[str, Any]]:
    m = res.mesh
    speed = node_values(res, np.sqrt(res.vy**2 + res.vr**2))
    temp = node_values(res, res.t_static)
    mach = node_values(res, res.mach)
    cols = np.linspace(0, m.n_xi - 1, samples).round().astype(np.int64)
    lines = []
    for lev in levels:
        ys, rs, vs, ts, ms = [], [], [], [], []
        for i in cols:
            idx = np.arange(i * m.n_eta, (i + 1) * m.n_eta)
            p = res.psi[idx]
            j = int(np.clip(np.searchsorted(p, lev) - 1, 0, m.n_eta - 2))
            w = (lev - p[j]) / (p[j + 1] - p[j]) if p[j + 1] != p[j] else 0.0
            a, b = idx[j], idx[j + 1]
            ys.append(m.y[a])
            rs.append(m.r[a] + w * (m.r[b] - m.r[a]))
            vs.append(speed[a] + w * (speed[b] - speed[a]))
            ts.append(temp[a] + w * (temp[b] - temp[a]))
            ms.append(mach[a] + w * (mach[b] - mach[a]))
        lines.append(
            {
                "psi": lev,
                "y": [round(float(v), 4) for v in ys],
                "r": [round(float(v), 4) for v in rs],
                "speed": [round(float(v), 1) for v in vs],
                "tStatic": [round(float(v), 1) for v in ts],
                "mach": [round(float(v), 3) for v in ms],
            }
        )
    return lines


def section_means(res: FlowResult, ys: list[float]) -> list[dict[str, float]]:
    m = res.mesh
    per_col = 2 * (m.n_eta - 1)
    col_y = m.y[:: m.n_eta]
    out = []
    for target in ys:
        i = int(np.clip(np.searchsorted(col_y, target) - 1, 0, m.n_xi - 2))
        s = slice(i * per_col, (i + 1) * per_col)
        w = res.rho[s] * np.abs(res.vy[s])
        out.append(
            {
                "y": round(target, 3),
                "mach": round(float(np.sum(w * res.mach[s]) / np.sum(w)), 4),
                "speed": round(float(np.sum(w * np.hypot(res.vy[s], res.vr[s])) / np.sum(w)), 1),
            }
        )
    return out


def validate_throughflow() -> dict[str, Any]:
    """Straight annulus, constant density: exact solution is uniform axial velocity."""
    hub = curve([(0.0, 0.5), (1.0, 0.5), (2.0, 0.5)])
    cas = curve([(0.0, 0.9), (1.0, 0.9), (2.0, 0.9)])
    rho0, mdot = 1.2, 50.0
    ch = Channel("check", 0.0, 2.0, hub, cas, mdot, [(0.0, 300.0, 101.325, 1.4)])
    exact = mdot / (rho0 * math.pi * ((0.9 * UNIT_M) ** 2 - (0.5 * UNIT_M) ** 2))
    errs = []
    for n_eta in (11, 21, 41):
        res = throughflow(ch, 41, n_eta, rho_const=rho0)
        errs.append(float(np.max(np.abs(res.vy - exact)) / exact))
    order = math.log(errs[1] / errs[2]) / math.log(2.0)
    # Linear elements: velocity (a derivative) should converge at first order or better.
    assert errs[2] < 0.005, f"uniform annulus check failed: {errs[2]:.2e}"
    assert order > 0.9, f"uniform annulus convergence order {order:.2f} below 1"
    return {
        "uniformAnnulusMaxVelocityError": errs[2],
        "uniformAnnulusErrorsBy11_21_41RadialNodes": errs,
        "uniformAnnulusObservedOrder": order,
    }


def run_cfd(cyc: dict[str, Any], fp: dict[str, Any]) -> dict[str, Any]:
    st = cyc["stations"]
    y = fp["stationsY"]
    c = fp["curves"]
    hot, cold = 1.33, 1.4
    f = cyc["f"]
    buf = 0.4
    core = Channel(
        "core", y["splitter"], y["coreExit"] + buf, curve(with_buffer(c["coreHub"], buf)),
        curve(with_buffer(c["coreCasing"], buf)),
        cyc["mdot_core"],
        [
            (y["splitter"], st["13"]["T"], st["13"]["P"], cold),
            (y["boosterTE"], st["24"]["T"], st["24"]["P"], cold),
            (y["hpcLE"], st["24"]["T"], st["24"]["P"], cold),
            (y["hpcTE"], st["30"]["T"], st["30"]["P"], cold),
            (y["combIn"], st["30"]["T"], st["30"]["P"], cold),
            (y["combOut"], st["4"]["T"], st["4"]["P"], hot),
            (y["hptLE"], st["4"]["T"], st["4"]["P"], hot),
            (y["hptTE"], st["45"]["T"], st["45"]["P"], hot),
            (y["lptLE"], st["45"]["T"], st["45"]["P"], hot),
            (y["lptTE"], st["5"]["T"], st["5"]["P"], hot),
            (y["coreExit"], st["5"]["T"], st["5"]["P"], hot),
        ],
    )  # fmt: skip
    bypass = Channel(
        "bypass", y["splitter"], y["bypassExit"] + buf, curve(with_buffer(c["bypassInner"], buf)),
        curve(with_buffer(c["bypassOuter"], buf)), cyc["mdot_bypass"],
        [(y["splitter"], st["13"]["T"], st["13"]["P"], cold),
         (y["bypassExit"], st["13"]["T"], st["13"]["P"], cold)],
    )  # fmt: skip
    intake = Channel(
        "intake", -4.15, y["fanLE"] + buf, curve(with_buffer(c["intakeHub"], buf)),
        curve(with_buffer(c["intakeCasing"], buf)),
        cyc["mdot"] * (1 + 0.0),
        [(-4.15, st["2"]["T"], st["2"]["P"], cold), (y["fanLE"], st["2"]["T"], st["2"]["P"], cold)],
    )  # fmt: skip
    # mdot_core in the hot section includes fuel; the stream function carries the
    # air mass flow, which differs by f (about 2 %): noted, kept for simplicity.
    _ = f

    validation = validate_throughflow()
    design_points: dict[str, list[tuple[float, float]]] = {
        "core": [
            (y["splitter"], DESIGN_MACH["25"]), (y["hpcLE"], DESIGN_MACH["24"]),
            (y["hpcTE"], DESIGN_MACH["30"]), (y["hptLE"], DESIGN_MACH["4"]),
            (y["hptTE"], DESIGN_MACH["45"]), (y["lptTE"], DESIGN_MACH["5"]),
        ],
        "bypass": [(y["ogv"], DESIGN_MACH["13"])],
        "intake": [(y["fanLE"], FAN_FACE_MACH)],
    }  # fmt: skip
    results: dict[str, Any] = {}
    for ch, res_xi, res_eta, n_lines in (
        (core, 700, 34, 7),
        (bypass, 320, 26, 6),
        (intake, 120, 24, 6),
    ):
        fine = throughflow(ch, res_xi, res_eta)
        coarse = throughflow(ch, res_xi // 2, res_eta // 2 + 1)
        probe_ys = [s[0] for s in ch.stations]
        mean_fine = section_means(fine, probe_ys)
        mean_coarse = section_means(coarse, probe_ys)
        # Absolute change in section-averaged Mach between the two meshes: relative change
        # is meaningless in the combustor, where Mach is about 0.03.
        grid_diff = max(
            abs(a["mach"] - b["mach"]) for a, b in zip(mean_fine, mean_coarse, strict=True)
        )
        # Interior maximum: cells in the first and last three columns touch the imposed
        # inflow/outflow planes, where the axial-flow boundary condition is an idealisation.
        per_col = 2 * (fine.mesh.n_eta - 1)
        col = np.arange(len(fine.mach)) // per_col
        interior = (col >= 3) & (col <= fine.mesh.n_xi - 5)
        max_mach = float(np.max(fine.mach[interior]))
        design = design_points[ch.name]
        by_y = {
            round(sec["y"], 3): sec["mach"] for sec in section_means(fine, [d[0] for d in design])
        }
        design_dev = max(abs(by_y[round(yy, 3)] - m) for yy, m in design)
        assert design_dev < 0.02, f"{ch.name}: CFD departs from 1D design Mach by {design_dev:.3f}"
        assert grid_diff < 0.01, f"{ch.name}: grid dependence dMach {grid_diff:.4f}"
        assert max_mach < 0.95, f"{ch.name}: local Mach {max_mach:.2f} too high for this model"
        levels = [float(v) for v in np.linspace(0.08, 0.92, n_lines)]
        results[ch.name] = {
            "mdot": round(ch.mdot, 2),
            "streamlines": streamlines(fine, levels, 140 if ch.name == "core" else 90),
            "sections": mean_fine,
            "checks": {
                "designMachMaxDeviation": round(design_dev, 4),
                "designMachCheck": "section-mean Mach vs the 1D continuity target used to size "
                "each station",
                "gridDependenceMaxMachChange": round(grid_diff, 5),
                "gridDependenceMetric": "max |dMach| of section means, coarse vs fine mesh",
                "maxLocalMach": round(max_mach, 3),
                "maxLocalMachScope": "interior cells (3 columns in from inflow and outflow)",
                "densityIterations": fine.iterations,
                "meshNodes": len(fine.mesh.y),
            },
        }
    results["validation"] = validation
    return results


# --------------------------------------------------------------------------------------
# 4. FEA: last-stage HPC disk (plane stress, variable thickness, axisymmetric)
# --------------------------------------------------------------------------------------

DISK_MATERIAL: Final[dict[str, float]] = {
    # Typical published values for wrought Inconel 718 near 600 C; not design allowables.
    "density": 8190.0,  # kg/m^3
    "E": 171e9,  # Pa
    "nu": 0.30,
    "alpha": 14.1e-6,  # 1/K, mean 20-600 C
}


def yield_strength(t_k: FloatArray) -> FloatArray:
    """0.2 % proof stress, linear fit to typical Inconel 718 data (MPa)."""
    out: FloatArray = 1100.0 - 0.20 * (t_k - 293.0)
    return out


def ultimate_strength(t_k: float) -> float:
    return 1300.0 - 0.25 * (t_k - 293.0)


def disk_fe(
    r_nodes: FloatArray,
    h_of_r: Any,
    omega: float,
    rim_pressure: float,
    delta_t_of_r: Any,
    mat: dict[str, float],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Radial displacement FE for a rotating annular disk. Returns (r_gauss, s_r, s_t)."""
    e, nu, alpha, rho = mat["E"], mat["nu"], mat["alpha"], mat["density"]
    d = e / (1 - nu * nu) * np.array([[1.0, nu], [nu, 1.0]])
    n = len(r_nodes)
    kmat = np.zeros((n, n))
    f = np.zeros(n)
    gp = np.array([-1 / math.sqrt(3), 1 / math.sqrt(3)])
    r_g: list[float] = []
    for el in range(n - 1):
        r1, r2 = r_nodes[el], r_nodes[el + 1]
        length = r2 - r1
        for xi in gp:
            n1, n2 = 0.5 * (1 - xi), 0.5 * (1 + xi)
            r = n1 * r1 + n2 * r2
            h = float(h_of_r(r))
            b = np.array([[-1 / length, 1 / length], [n1 / r, n2 / r]])
            wgt = 0.5 * length * h * r
            idx = [el, el + 1]
            kmat[np.ix_(idx, idx)] += b.T @ d @ b * wgt
            eps_th = alpha * float(delta_t_of_r(r)) * np.array([1.0, 1.0])
            f[idx] += b.T @ d @ eps_th * wgt
            f[idx] += np.array([n1, n2]) * rho * omega**2 * r * wgt
    f[-1] += rim_pressure * float(h_of_r(r_nodes[-1])) * r_nodes[-1]
    u = np.linalg.solve(kmat, f)
    s_r: list[float] = []
    s_t: list[float] = []
    for el in range(n - 1):
        r1, r2 = r_nodes[el], r_nodes[el + 1]
        length = r2 - r1
        r = 0.5 * (r1 + r2)
        b = np.array([[-1 / length, 1 / length], [0.5 / r, 0.5 / r]])
        eps = b @ u[el : el + 2] - alpha * float(delta_t_of_r(r)) * np.array([1.0, 1.0])
        sig = d @ eps
        r_g.append(r)
        s_r.append(float(sig[0]))
        s_t.append(float(sig[1]))
    return np.array(r_g), np.array(s_r), np.array(s_t)


def validate_disk() -> dict[str, float]:
    """Uniform-thickness annulus against closed-form solutions (Timoshenko & Goodier)."""
    a, b, omega = 0.10, 0.40, 900.0
    mat = DISK_MATERIAL
    nu, rho, e, alpha = mat["nu"], mat["density"], mat["E"], mat["alpha"]
    r_nodes = np.linspace(a, b, 401)

    def one(_r: Any) -> Any:
        return 0.03

    def zero(_r: Any) -> Any:
        return 0.0

    r, s_r, s_t = disk_fe(r_nodes, one, omega, 0.0, zero, mat)
    k = (3 + nu) / 8 * rho * omega**2
    sr_exact = k * (a * a + b * b - a * a * b * b / r**2 - r**2)
    st_exact = k * (a * a + b * b + a * a * b * b / r**2 - (1 + 3 * nu) / (3 + nu) * r**2)
    peak = float(np.max(np.abs(st_exact)))
    err_rot = float(max(np.max(np.abs(s_r - sr_exact)), np.max(np.abs(s_t - st_exact))) / peak)

    g = 150.0

    def dtf(rr: Any) -> Any:
        return g * ((rr - a) / (b - a)) ** 2

    r2, s_r2, s_t2 = disk_fe(r_nodes, one, 0.0, 0.0, dtf, mat)

    def integral(upper: float) -> float:
        xs = np.linspace(a, upper, 2001)
        return float(np.trapezoid(dtf(xs) * xs, xs))

    total = integral(b)
    sr_th = np.array(
        [
            alpha * e / rr**2 * ((rr * rr - a * a) / (b * b - a * a) * total - integral(rr))
            for rr in r2
        ]
    )
    st_th = np.array(
        [
            alpha * e / rr**2
            * ((rr * rr + a * a) / (b * b - a * a) * total + integral(rr) - dtf(rr) * rr * rr)
            for rr in r2
        ]
    )  # fmt: skip
    peak_th = float(np.max(np.abs(st_th)))
    err_th = float(max(np.max(np.abs(s_r2 - sr_th)), np.max(np.abs(s_t2 - st_th))) / peak_th)
    assert err_rot < 0.005, f"rotating disk check failed: {err_rot:.3%}"
    assert err_th < 0.005, f"thermal disk check failed: {err_th:.3%}"
    return {"rotatingDiskMaxError": err_rot, "thermalDiskMaxError": err_th}


def run_fea(cyc: dict[str, Any], fp: dict[str, Any]) -> dict[str, Any]:
    u = UNIT_M
    hub30 = fp["radii"]["hpcExitHub"] * u
    tip30 = fp["radii"]["hpcExitTip"] * u
    b = hub30 - 0.018  # disk rim below the blade platform and dovetail
    a = 0.115  # bore radius, clear of the shafts
    omega = REF["Nc"] * 2 * math.pi / 60
    # Blade pull: 76 blades, 15 g each including platform and dovetail, centre of mass at
    # mid-span of the annulus.
    n_blades, m_blade = 76, 0.015
    r_cg = 0.5 * (hub30 + tip30)
    pull = n_blades * m_blade * omega**2 * r_cg
    h_pts = [
        (a, 0.118), (a + 0.04, 0.104), (a + 0.085, 0.055), (a + 0.13, 0.026), (b - 0.06, 0.020),
        (b - 0.02, 0.030), (b, 0.040),
    ]  # fmt: skip
    h_curve = curve(h_pts)
    rim_p = pull / (2 * math.pi * b * float(h_curve(b)))
    t30 = cyc["stations"]["30"]["T"]
    t_rim = t30 - 20.0
    g_ref = 110.0  # rim-to-bore steady metal temperature difference, K
    t_bore = t_rim - g_ref

    def shape(rr: Any) -> Any:
        return ((rr - a) / (b - a)) ** 2

    def no_heat(_r: Any) -> Any:
        return 0.0

    def gradient(rr: Any) -> Any:
        return g_ref * shape(rr)

    r_nodes = np.linspace(a, b, 241)
    r_c, sr_c, st_c = disk_fe(r_nodes, h_curve, omega, rim_p, no_heat, DISK_MATERIAL)
    _, sr_t, st_t = disk_fe(r_nodes, h_curve, 0.0, 0.0, gradient, DISK_MATERIAL)
    sr, st = sr_c + sr_t, st_c + st_t
    vm = np.sqrt(sr * sr - sr * st + st * st) / 1e6
    t_metal = t_bore + g_ref * shape(r_c)
    sf = yield_strength(t_metal) / vm
    h_c = h_curve(r_c)
    mean_hoop = float(np.sum(st_c * h_c) / np.sum(h_c)) / 1e6  # centrifugal only, area-weighted
    t_avg = float(np.sum(t_metal * h_c) / np.sum(h_c))
    burst_margin = math.sqrt(0.85 * ultimate_strength(t_avg) / mean_hoop)
    validation = validate_disk()
    assert 1.1 < float(np.min(sf)) < 4.0, f"disk safety factor {np.min(sf):.2f} is implausible"

    def mpa(arr: FloatArray) -> list[float]:
        return [round(float(v) / 1e6, 2) for v in arr]

    keep = np.linspace(0, len(r_c) - 1, 60).round().astype(np.int64)
    return {
        "geometry": {
            "boreRadius": a,
            "rimRadius": b,
            "radiusM": [round(float(v), 4) for v in r_c[keep]],
            "thicknessM": [round(float(v), 4) for v in h_c[keep]],
            "profile": [[round(p[0], 4), round(p[1], 4)] for p in h_pts],
            "blades": n_blades,
            "bladeMassKg": m_blade,
        },
        "material": {
            "name": "Inconel 718 (typical published values)",
            **DISK_MATERIAL,
            "yieldMPa": "1100 - 0.20 (T - 293 K)",
            "ultimateMPa": "1300 - 0.25 (T - 293 K)",
        },
        "reference": {
            "omega": omega,
            "rpm": REF["Nc"],
            "rimPressureMPa": rim_p / 1e6,
            "bladePullN": pull,
            "tRimK": t_rim,
            "tBoreK": t_bore,
            "gradientK": g_ref,
        },
        "centrifugal": {"sr": mpa(sr_c[keep]), "st": mpa(st_c[keep])},
        "thermal": {"sr": mpa(sr_t[keep]), "st": mpa(st_t[keep])},
        "results": {
            "peakVonMisesMPa": round(float(np.max(vm)), 1),
            "peakAtRadiusM": round(float(r_c[int(np.argmax(vm))]), 4),
            "minSafetyFactorYield": round(float(np.min(sf)), 3),
            "meanHoopStressMPa": round(mean_hoop, 1),
            "burstSpeedMargin": round(burst_margin, 3),
            "utilisationFactor": 0.85,
        },
        "validation": validation,
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def rounded(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [rounded(v) for v in obj]
    return obj


def sampled_curves(fp: dict[str, Any], n: int = 161) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, pts in fp["curves"].items():
        xs = [p[0] for p in pts]
        ys = np.linspace(min(xs), max(xs), n)
        out[name] = {
            "y": [round(float(v), 4) for v in ys],
            "r": [round(float(v), 4) for v in curve(pts)(ys)],
        }
    return out


def main() -> None:
    cyc = cycle_analysis()
    fp = size_flowpath(cyc)
    cfd = run_cfd(cyc, fp)
    fea = run_fea(cyc, fp)
    st = cyc["stations"]
    payload = {
        "meta": {
            "generator": "engineering.py",
            "unitMetres": UNIT_M,
            "fanTipRadiusM": FAN_TIP_RADIUS_M,
            "assumptions": [
                "Station data: FD001 training means at sea-level static.",
                "Fan tip radius 1.55 m; fan-face axial Mach 0.60.",
                "Burner pressure loss 5 %, burner efficiency 0.99, mechanical efficiency 0.99.",
                "Air cp(T) from ideal-gas tables; combustion products 3 % higher.",
                "No cooling or customer bleed flows in the cycle.",
                "Through-flow CFD: inviscid, irrotational, axisymmetric; no blade swirl or loss.",
                "Disk FEA: plane stress, linear elastic, temperature-independent E and alpha.",
            ],
        },
        "cycle": {
            "stations": {
                k: {
                    "name": v["name"],
                    "T_K": round(v["T"], 2),
                    "T_R": round(v["T"] * 1.8, 2),
                    "P_kPa": round(v["P"], 2),
                    "P_psia": round(v["P"] / PSI_TO_KPA, 3),
                    "source": v["source"],
                }
                for k, v in st.items()
            },
            "compressorPolytropicEfficiency": cyc["e_c"],
            "turbinePolytropicEfficiency": cyc["e_t"],
            "hpcIsentropicEfficiency": cyc["eta_hpc"],
            "fanIsentropicEfficiency": cyc["eta_fan"],
            "fanPressureRatio": st["13"]["P"] / st["2"]["P"],
            "hpcPressureRatio": st["30"]["P"] / st["24"]["P"],
            "overallPressureRatio": st["30"]["P"] / st["2"]["P"],
            "fuelAirRatio": cyc["f"],
            "massFlowKgS": cyc["mdot"],
            "coreMassFlowKgS": cyc["mdot_core"],
            "bypassMassFlowKgS": cyc["mdot_bypass"],
            "bypassJetVelocity": cyc["v19"],
            "coreJetVelocity": cyc["v9"],
            "thrustN": cyc["thrust"],
            "thrustLbf": cyc["thrust"] / 4.448222,
            "tsfcMgPerNs": cyc["tsfc"] * 1e6,
            "tsfcLbPerLbfH": cyc["tsfc"] * 3600 * 9.80665,
            "fuelFlowKgS": cyc["fuel"],
            "fanTipSpeed": cyc["fan_tip_speed"],
            "hpcWorkKJkg": cyc["w_hpc"] / 1000,
            "lpWorkKJkg": cyc["w_lp"] / 1000,
        },
        "flowpath": {
            "stationsY": fp["stationsY"],
            "areasM2": {k: v * UNIT_M**2 for k, v in fp["areasUnits2"].items()},
            "radiiUnits": fp["radii"],
            "curves": sampled_curves(fp),
        },
        "cfd": cfd,
        "fea": fea,
    }
    text = json.dumps(rounded(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    OUT_PATH.write_text(text, encoding="utf-8")

    c = payload["cycle"]
    print("AeroPulse engineering models complete")
    print(
        f"  Cycle: OPR {c['overallPressureRatio']:.1f}, fan PR {c['fanPressureRatio']:.2f}, "
        f"HPC PR {c['hpcPressureRatio']:.1f}, e_c {c['compressorPolytropicEfficiency']:.3f}, "
        f"HPC eta {c['hpcIsentropicEfficiency']:.3f}, e_t {c['turbinePolytropicEfficiency']:.3f}"
    )
    print(
        f"  T4 {st['4']['T']:.0f} K, f {c['fuelAirRatio']:.4f}, "
        f"mass flow {c['massFlowKgS']:.0f} kg/s "
        f"(core {c['coreMassFlowKgS']:.1f}), thrust {c['thrustN'] / 1000:.0f} kN "
        f"({c['thrustLbf']:,.0f} lbf), TSFC {c['tsfcLbPerLbfH']:.3f} lb/(lbf h), "
        f"fan tip {c['fanTipSpeed']:.0f} m/s"
    )
    for name in ("core", "bypass", "intake"):
        ck = cfd[name]["checks"]
        print(
            f"  CFD {name}: design-Mach deviation {ck['designMachMaxDeviation']:.4f}, grid change "
            f"{ck['gridDependenceMaxMachChange']:.4f}, max Mach {ck['maxLocalMach']:.2f}, "
            f"{ck['meshNodes']} nodes, {ck['densityIterations']} density iterations"
        )
    print(f"  CFD validation: {cfd['validation']}")
    print(f"  CFD core sections: {cfd['core']['sections']}")
    res = fea["results"]
    print(
        f"  FEA disk: peak von Mises {res['peakVonMisesMPa']} MPa at r = {res['peakAtRadiusM']} m, "
        f"min yield safety factor {res['minSafetyFactorYield']}, burst margin "
        f"{res['burstSpeedMargin']}"
    )
    print(f"  FEA validation: {fea['validation']}")
    print(f"  Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
