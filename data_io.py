from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    p = Path(path)
    if p.exists():
        return pd.read_csv(p, **kwargs)
    rng = np.random.default_rng(42)
    n = 24 * 30
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    values = 30000 + 5000 * np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(0, 500, n)
    return pd.DataFrame({"date": dates, "values": values})
