"""
Analysis entry point for the API.

Runs steady-state kinematics on each CSV and returns a single combined
velocity + REGR profile in the shape expected by the frontend.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from backend.analysis.kinematics import compute_steady_state_kinematics


def _profile_to_api(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Map one kinematics result to API shape: velocity and regr with x, y lists."""
    x = np.asarray(profile["lDomain"])
    return {
        "velocity": {
            "x": x.tolist(),
            "y": np.asarray(profile["velocityProfile"]).tolist(),
        },
        "regr": {
            "x": x.tolist(),
            "y": np.asarray(profile["strainProfile"]).tolist(),
        },
    }


def _combine_profiles(profiles: List[Dict[str, Any]], n_pts: int = 500) -> Dict[str, Any]:
    """Interpolate all profiles onto a common domain and average."""
    all_L = np.concatenate([p["lDomain"] for p in profiles])
    L_min, L_max = float(np.min(all_L)), float(np.max(all_L))
    L_common = np.linspace(L_min, L_max, n_pts)

    V_list = []
    R_list = []
    for p in profiles:
        L = p["lDomain"]
        V_list.append(np.interp(L_common, L, p["velocityProfile"]))
        R_list.append(np.interp(L_common, L, p["strainProfile"]))

    V_mean = np.mean(V_list, axis=0)
    R_mean = np.mean(R_list, axis=0)

    return {
        "velocity": {"x": L_common.tolist(), "y": V_mean.tolist()},
        "regr": {"x": L_common.tolist(), "y": R_mean.tolist()},
    }


def run_analysis(csv_paths: List[str]) -> Dict[str, Any]:
    """
    Run steady-state kinematics on each CSV and return a single combined result.

    Parameters
    ----------
    csv_paths
        List of paths to CSV files (from upload or extracted from ZIP).

    Returns
    -------
    dict
        {
            "velocity": { "x": [...], "y": [...] },
            "regr":     { "x": [...], "y": [...] },
        }
    """
    if not csv_paths:
        return {"velocity": {"x": [], "y": []}, "regr": {"x": [], "y": []}}

    profiles: List[Dict[str, Any]] = []
    for path in csv_paths:
        profile = compute_steady_state_kinematics(path, plot=False)
        profiles.append(profile)

    if len(profiles) == 1:
        return _profile_to_api(profiles[0])
    return _combine_profiles(profiles)
