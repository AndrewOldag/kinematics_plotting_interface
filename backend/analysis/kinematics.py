"""
Kinematics analysis extracted from kinematics_pretty_plot.ipynb.

Computes velocity and REGR (strain rate) profiles from CSV data
(distance, velocity in pixels/frame) via logistic fit and gradient.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def logistic(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a / (1 + np.exp(-b * (x - c)))


def compute_steady_state_kinematics(
    csv_file: str,
    RELcutoff: float = 0.10,
    PERcutoff: float = 0.95,
    ABScutoff: float = 1e-3,
    plot: bool = False,
    pixel_to_micron: float = 0.325,
) -> Dict[str, Any]:
    """
    Load a single CSV of [distance, velocity], fit logistic, compute REGR.

    CSV must have at least 2 columns: distance (px), velocity (px/frame).
    Frame interval is inferred from filename: "subset" -> 60 s/frame, else 30 s/frame.

    Returns a dict with velocityProfile, strainProfile (REGR), lDomain, units, etc.
    """
    filename = os.path.basename(csv_file).lower()

    if "subset" in filename:
        frame_interval_sec = 60
    else:
        frame_interval_sec = 30

    df = pd.read_csv(csv_file, header=None)
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least 2 columns: [distance, velocity]")

    L_raw = df.iloc[:, 0].values
    V_raw = df.iloc[:, 1].values

    mask = np.isfinite(L_raw) & np.isfinite(V_raw)
    L_raw = L_raw[mask] * pixel_to_micron
    V_raw = V_raw[mask] * pixel_to_micron * (60 / frame_interval_sec)

    p0 = [np.max(V_raw), 0.002, np.median(L_raw)]
    bounds = ([0, -np.inf, 0], [np.inf, np.inf, np.inf])
    popt, _ = curve_fit(logistic, L_raw, V_raw, p0=p0, bounds=bounds)

    L_eval = np.linspace(np.min(L_raw), np.max(L_raw), 500)
    V_fit = logistic(L_eval, *popt)

    REGR = np.gradient(V_fit, L_eval)

    maxStrain = np.max(REGR)
    EVANS = REGR > maxStrain * (1 - RELcutoff)

    idx_sorted = np.argsort(REGR)[::-1]
    cumsum_strain = np.cumsum(REGR[idx_sorted]) / np.sum(REGR)
    PER = np.zeros_like(REGR, dtype=bool)
    PER[idx_sorted[cumsum_strain < PERcutoff]] = True

    ABS = REGR > ABScutoff

    result: Dict[str, Any] = {
        "type": "steadyState",
        "lDomain": L_eval,
        "velocityProfile": V_fit,
        "strainProfile": REGR,
        "raw_domain": L_raw,
        "raw_velocity": V_raw,
        "fit_params": popt.tolist(),
        "EVANSZONE": EVANS,
        "PERZONE": PER,
        "ABSZONE": ABS,
        "EVANSZONE_WIDTH": float(np.trapz(EVANS.astype(float), L_eval)),
        "PERZONE_WIDTH": float(np.trapz(PER.astype(float), L_eval)),
        "ABSZONE_WIDTH": float(np.trapz(ABS.astype(float), L_eval)),
        "maxREGR": float(maxStrain),
        "maxLocation": float(L_eval[np.argmax(REGR)]),
        "velocity_units": "μm/min",
        "regr_units": "1/min",
        "interval": f"{frame_interval_sec} sec/frame",
    }

    if plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            pass
        else:
            sample_name = os.path.basename(os.path.dirname(csv_file))
            plt.figure(figsize=(10, 6))
            plt.subplot(2, 1, 1)
            plt.plot(L_raw, V_raw, ".k", label="Raw data")
            plt.plot(L_eval, V_fit, "r-", label="Logistic fit", linewidth=2)
            plt.ylabel(f"Velocity ({result['velocity_units']})")
            plt.title(f"{sample_name} — Interval: {result['interval']}")
            plt.legend()
            plt.subplot(2, 1, 2)
            plt.plot(L_eval, REGR, "b-", label="REGR")
            plt.plot(L_eval, EVANS * maxStrain, "c-", label="Evans zone")
            plt.plot(L_eval, PER * maxStrain, "r-", label="Percent zone")
            plt.plot(L_eval, ABS * maxStrain, "y-", label="ABS zone")
            plt.xlabel("Distance from tip (μm)")
            plt.ylabel(f"REGR ({result['regr_units']})")
            plt.legend()
            plt.tight_layout()
            plt.show()

    return result
