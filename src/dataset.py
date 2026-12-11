"""Carga común, splits temporales, métricas y Dataset de ventanas para PyTorch."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_poisson_deviance

TRAIN_END = pd.Timestamp("2026-04-01")
VALID_END = pd.Timestamp("2026-07-01")
TEST_END  = pd.Timestamp("2026-10-01")
HORIZON = 24
SEQ_LEN = 168

WEATHER_COLS = [
    "temperature_c", "humidity_pct", "precipitation_mm",
    "wind_kmh", "pm10", "pm2_5", "us_aqi",
]
WEATHER_Z = [f"{c}_z" for c in WEATHER_COLS]
CAL_COLS  = ["hora_sin", "hora_cos", "dow_sin", "dow_cos", "is_weekend"]
LAG_COLS  = ["lag_24_log", "lag_48_log", "lag_168_log", "media_7d_log"]


def metricas(y, p) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, None)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "Poisson": float(mean_poisson_deviance(y, p)),
    }


def load_prepared_arrays(data_path: Path) -> dict:
    df = pd.read_parquet(data_path)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values(["estacion", "ts"]).reset_index(drop=True)

    stations = sorted(df["estacion"].unique())
    station2id = {s: i for i, s in enumerate(stations)}
    df["station_id"] = df["estacion"].map(station2id).astype("int64")

    # Calendario cíclico
    df["hora_sin"]   = np.sin(2 * np.pi * df["hora"] / 24.0).astype("float32")
    df["hora_cos"]   = np.cos(2 * np.pi * df["hora"] / 24.0).astype("float32")
    df["dow_sin"]    = np.sin(2 * np.pi * df["dia_semana"] / 7.0).astype("float32")
    df["dow_cos"]    = np.cos(2 * np.pi * df["dia_semana"] / 7.0).astype("float32")
    df["is_weekend"] = (df["dia_semana"] >= 5).astype("float32")

    # Estandarización del clima usando SOLO train
    train_mask = df["ts"] < TRAIN_END
    w_mean = df.loc[train_mask, WEATHER_COLS].mean()
    w_std  = df.loc[train_mask, WEATHER_COLS].std().replace(0, 1.0)
    for c in WEATHER_COLS:
        df[f"{c}_z"] = ((df[c] - w_mean[c]) / w_std[c]).astype("float32")

    # Lags explícitos con horizonte 24h
    g = df.groupby("station_id")["demanda"]
    df["lag_24_log"]   = np.log1p(g.shift(24).fillna(0.0)).astype("float32")
    df["lag_48_log"]   = np.log1p(g.shift(48).fillna(0.0)).astype("float32")
    df["lag_168_log"]  = np.log1p(g.shift(168).fillna(0.0)).astype("float32")
    df["media_7d_log"] = np.log1p(
        g.transform(lambda s: s.shift(24).rolling(168).mean()).fillna(0.0)
    ).astype("float32")

    df["pos_in_station"] = df.groupby("station_id").cumcount()
    min_history = HORIZON + SEQ_LEN - 1
    valid_w = df["pos_in_station"] >= min_history

    return {
        "df": df,
        "stations": stations,
        "demand_log": np.log1p(df["demanda"].to_numpy(dtype=np.float32)),
        "y": df["demanda"].to_numpy(dtype=np.float32),
        "station": df["station_id"].to_numpy(dtype=np.int64),
        "cal": df[CAL_COLS].to_numpy(dtype=np.float32),
        "lag": df[LAG_COLS].to_numpy(dtype=np.float32),
        "weather": df[WEATHER_Z].to_numpy(dtype=np.float32),
        "idx_train": np.flatnonzero(valid_w & (df["ts"] < TRAIN_END)),
        "idx_valid": np.flatnonzero(valid_w & (df["ts"] >= TRAIN_END) & (df["ts"] < VALID_END)),
        "idx_test":  np.flatnonzero(valid_w & (df["ts"] >= VALID_END) & (df["ts"] < TEST_END)),
    }


class EcobiciWindowDataset(Dataset):
    """Ventana de 168h [t-191 .. t-24] + covariables del instante objetivo t."""
    def __init__(self, bundle: dict, indices: np.ndarray, use_weather_target: bool = True, use_weather_seq: bool = True):
        self.demand_log = bundle["demand_log"]
        self.y = bundle["y"]
        self.station = bundle["station"]
        self.cal = bundle["cal"]
        self.lag = bundle["lag"]
        self.weather = bundle["weather"]
        self.indices = indices
        self.use_weather_target = use_weather_target
        self.use_weather_seq = use_weather_seq

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        end = idx - HORIZON + 1
        start = end - SEQ_LEN

        seq_parts = [self.demand_log[start:end, None], self.cal[start:end, :4]]
        if self.use_weather_seq:
            seq_parts.append(self.weather[start:end])
        seq = np.concatenate(seq_parts, axis=1)  # (168, 5) o (168, 12)

        cov_parts = [self.cal[idx], self.lag[idx]]
        if self.use_weather_target:
            cov_parts.append(self.weather[idx])
        cov = np.concatenate(cov_parts)          # (9,) o (16,)

        return (
            torch.from_numpy(seq),
            torch.from_numpy(cov),
            torch.tensor(self.station[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


def save_split_preds(df: pd.DataFrame, indices: np.ndarray, yhat: np.ndarray, out_path: Path) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.iloc[indices][["estacion", "ts", "demanda"]].copy()
    out["yhat"] = np.asarray(yhat, dtype=float)
    out.to_parquet(out_path, index=False)
    return metricas(out["demanda"], out["yhat"])
