import numpy as np
import pandas as pd
import pytest


def make_panel(n_series: int = 4, start: str = "2008-01", end: str = "2026-09", seed: int = 7,
               covid: bool = True) -> pd.DataFrame:
    """Synthetic monthly arrivals: level x seasonal shape x slow growth x noise, with an
    optional collapse over 2020-02..2022-03. Deterministic."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start + "-01", end + "-01", freq="MS")
    t = np.arange(len(idx))
    out = {}
    for k in range(n_series):
        phase = k * 2
        seas = 1 + 0.25 * np.sin(2 * np.pi * (idx.month.values + phase) / 12)
        y = (50_000 * (k + 1)) * seas * (1 + 0.003 * t) * np.exp(rng.normal(0, 0.04, len(idx)))
        if covid:
            m = (idx >= "2020-02-01") & (idx <= "2022-03-01")
            y[m] = y[m] * 0.01
        out[f"S{k}"] = np.round(y)
    return pd.DataFrame(out, index=idx.rename("month"))


@pytest.fixture(scope="session")
def panel():
    return make_panel()


@pytest.fixture(scope="session")
def clean_panel():
    return make_panel(covid=False)
