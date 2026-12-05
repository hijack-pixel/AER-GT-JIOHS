from __future__ import annotations

from pathlib import Path

import joblib


def save_standardizer(scaler, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_standardizer(path: str | Path):
    path = Path(path)
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load scaler artifact: {path}. "
            "For the bundled scalers use NumPy 2, scikit-learn 1.6.1, and joblib>=1.4. "
            "For other scalers use the environment in which they were fitted."
        ) from exc

