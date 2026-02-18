"""
Sample data generator for RootKinematicsViewer.

Run:
    python sample_data.py

This will create a small folder structure under ./sample_data with
both genetic and environmental examples.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def make_logistic_profiles(
    out_dir: Path,
    n: int,
    v0: float,
    L: float,
    k: float,
    x0: float,
    label_prefix: str,
    noise: float = 0.05,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    x_um = np.linspace(0, 2000, 200)
    for i in range(n):
        v0_i = v0 * (1 + 0.1 * np.random.randn())
        L_i = L * (1 + 0.1 * np.random.randn())
        k_i = k * (1 + 0.05 * np.random.randn())
        x0_i = x0 * (1 + 0.05 * np.random.randn())

        exp_term = np.exp(-k_i * (x_um - x0_i))
        velocity = v0_i + L_i / (1.0 + exp_term)
        regr = (L_i * k_i * exp_term) / (1.0 + exp_term) ** 2

        velocity_noisy = velocity * (1 + noise * np.random.randn(len(velocity)))
        regr_noisy = regr * (1 + noise * np.random.randn(len(regr)))

        df = pd.DataFrame(
            {
                "x_um": x_um,
                "velocity": velocity_noisy,
                "regr": regr_noisy,
                # logistic parameters as scalar columns (metadata style)
                "v0": [v0_i] * len(x_um),
                "L": [L_i] * len(x_um),
                "k": [k_i] * len(x_um),
                "x0": [x0_i] * len(x_um),
            }
        )

        fname = f"{label_prefix}_{i+1:02d}.csv"
        df.to_csv(out_dir / fname, index=False)


def generate_genetic_example(root: Path) -> None:
    wt_dir = root / "genetic" / "WT"
    mut_dir = root / "genetic" / "Mutant"
    make_logistic_profiles(wt_dir, n=5, v0=0.0, L=50.0, k=0.005, x0=400.0, label_prefix="wt")
    make_logistic_profiles(
        mut_dir, n=5, v0=0.0, L=30.0, k=0.004, x0=600.0, label_prefix="mutant"
    )


def generate_environmental_example(root: Path) -> None:
    env_dir = root / "environmental"
    # control at 0 min and 60 min, perturbed at 60 min
    make_logistic_profiles(
        env_dir,
        n=4,
        v0=0.0,
        L=40.0,
        k=0.005,
        x0=500.0,
        label_prefix="control_t0min",
    )
    make_logistic_profiles(
        env_dir,
        n=4,
        v0=0.0,
        L=45.0,
        k=0.005,
        x0=520.0,
        label_prefix="control_t60min",
    )
    make_logistic_profiles(
        env_dir,
        n=4,
        v0=0.0,
        L=35.0,
        k=0.006,
        x0=550.0,
        label_prefix="stress_t60min",
    )


def main() -> None:
    root = Path("sample_data")
    generate_genetic_example(root)
    generate_environmental_example(root)
    print(f"Sample data written under {root.resolve()}")


if __name__ == "__main__":
    main()

