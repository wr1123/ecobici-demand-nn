#!/usr/bin/env python3
"""Pipeline consolidado de entrenamiento, evaluación y exportación ONNX (ECOBICI Demanda Horaria).

Uso típico:
  # Corrida completa (entrena GRU, TCN, LightGBM, optimiza ensamble y exporta ONNX + JSON)
  python train_prod.py

  # Solo reentrenar el modelo ganador (TCN) y exportar
  python train_prod.py --models tcn --epochs 12

  # Verificar pipeline y regenerar artefactos sin reentrenar (usa checkpoints existentes)
  python train_prod.py --skip-train
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import (  # noqa: E402
    EcobiciWindowDataset,
    TRAIN_END,
    VALID_END,
    TEST_END,
    WEATHER_COLS,
    load_prepared_arrays,
    metricas,
    save_split_preds,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ecobici_prod")


# ---------------------------------------------------------------------------
# Arquitecturas PyTorch
# ---------------------------------------------------------------------------
class GRUForecaster(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        cov_dim: int,
        n_stations: int,
        emb_dim: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.station_emb = nn.Embedding(n_stations, emb_dim)
        self.gru = nn.GRU(
            input_size=seq_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + emb_dim + cov_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor, cov: torch.Tensor, station_id: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(seq)
        x = torch.cat([h_n[-1], self.station_emb(station_id), cov], dim=1)
        return F.softplus(self.head(x).squeeze(-1)) + 1e-4


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel_size, dilation),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv1d(out_ch, out_ch, kernel_size, dilation),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.res(x)


class TCNForecaster(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        cov_dim: int,
        n_stations: int,
        emb_dim: int = 16,
        channels: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.station_emb = nn.Embedding(n_stations, emb_dim)
        layers, in_ch = [], seq_dim
        for d in dilations:
            layers.append(TCNBlock(in_ch, channels, kernel_size=3, dilation=d, dropout=dropout))
            in_ch = channels
        self.tcn = nn.Sequential(*layers)
        in_head = channels * 2 + emb_dim + cov_dim
        self.head = nn.Sequential(
            nn.LayerNorm(in_head),
            nn.Linear(in_head, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor, cov: torch.Tensor, station_id: torch.Tensor) -> torch.Tensor:
        h = self.tcn(seq.transpose(1, 2))
        x = torch.cat([h[:, :, -1], h.mean(dim=-1), self.station_emb(station_id), cov], dim=1)
        return F.softplus(self.head(x).squeeze(-1)) + 1e-4


# ---------------------------------------------------------------------------
# Utilidades de entrenamiento e inferencia
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(name: str, n_stations: int) -> nn.Module:
    if name == "gru_lags_clima":
        return GRUForecaster(seq_dim=5, cov_dim=16, n_stations=n_stations)
    if name == "tcn_lags_clima":
        return TCNForecaster(seq_dim=5, cov_dim=16, n_stations=n_stations)
    raise ValueError(f"Modelo PyTorch no soportado: {name}")


@torch.no_grad()
def predict_pytorch(
    model: nn.Module,
    bundle: dict,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
    num_workers: int = 4,
) -> np.ndarray:
    ds = EcobiciWindowDataset(bundle, indices, use_weather_target=True, use_weather_seq=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    model.eval()
    preds = []
    for seq, cov, sid, _ in loader:
        seq, cov, sid = seq.to(device, non_blocking=True), cov.to(device, non_blocking=True), sid.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p = model(seq, cov, sid)
        preds.append(p.float().cpu().numpy())
    return np.concatenate(preds)


def train_pytorch_model(
    name: str,
    bundle: dict,
    ckpt_path: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    num_workers: int,
) -> nn.Module:
    model = build_model(name, n_stations=len(bundle["stations"])).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Entrenando %s | params=%s | device=%s", name, f"{n_params:,}", device)

    ds_tr = EcobiciWindowDataset(bundle, bundle["idx_train"], use_weather_target=True, use_weather_seq=False)
    ds_va = EcobiciWindowDataset(bundle, bundle["idx_valid"], use_weather_target=True, use_weather_seq=False)
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    criterion = nn.PoissonNLLLoss(log_input=False, full=False, eps=1e-6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_poisson = float("inf")
    no_improve = 0

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for seq, cov, sid, y in tr_loader:
            seq = seq.to(device, non_blocking=True)
            cov = cov.to(device, non_blocking=True)
            sid = sid.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(seq, cov, sid)
                loss = criterion(pred, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        model.eval()
        va_preds, va_y = [], []
        with torch.no_grad():
            for seq, cov, sid, y in va_loader:
                seq, cov, sid = seq.to(device, non_blocking=True), cov.to(device, non_blocking=True), sid.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    p = model(seq, cov, sid)
                va_preds.append(p.float().cpu().numpy())
                va_y.append(y.numpy())

        m = metricas(np.concatenate(va_y), np.concatenate(va_preds))
        elapsed = time.perf_counter() - t0
        cur_lr = scheduler.get_last_lr()[0]
        log.info(
            "Ep %02d/%02d (%.1fs) | lr=%.2e | val MAE=%.4f RMSE=%.4f Poisson=%.4f",
            ep, epochs, elapsed, cur_lr, m["MAE"], m["RMSE"], m["Poisson"],
        )

        if m["Poisson"] < best_poisson:
            best_poisson = m["Poisson"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("Early stopping en época %d (mejor val Poisson=%.4f)", ep, best_poisson)
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model


def train_and_eval_lgbm(bundle: dict, valid_dir: Path, preds_dir: Path) -> None:
    try:
        import lightgbm as lgb
    except ImportError:
        log.warning("LightGBM no instalado; se omite reentrenamiento de lgbm_lags.")
        return

    df = bundle["df"]
    g = df.groupby("station_id")["demanda"]
    df_lgb = df[["estacion", "station_id", "ts", "hora", "dia_semana", "demanda"]].copy()
    df_lgb["lag_24"] = g.shift(24)
    df_lgb["lag_48"] = g.shift(48)
    df_lgb["lag_168"] = g.shift(168)
    df_lgb["media_7d"] = g.transform(lambda s: s.shift(24).rolling(168).mean())
    feats = ["station_id", "hora", "dia_semana", "lag_24", "lag_48", "lag_168", "media_7d"]

    tr_sub = df_lgb.iloc[bundle["idx_train"]]
    va_sub = df_lgb.iloc[bundle["idx_valid"]]
    te_sub = df_lgb.iloc[bundle["idx_test"]]

    log.info("Entrenando lgbm_lags (Poisson)...")
    model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        tr_sub[feats],
        tr_sub["demanda"],
        eval_set=[(va_sub[feats], va_sub["demanda"])],
        categorical_feature=["station_id"],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    vm = save_split_preds(df, bundle["idx_valid"], model.predict(va_sub[feats]), valid_dir / "lgbm_lags.parquet")
    tm = save_split_preds(df, bundle["idx_test"], model.predict(te_sub[feats]), preds_dir / "lgbm_lags.parquet")
    log.info("lgbm_lags | VALID=%s | TEST=%s", vm, tm)

    # Baselines estadísticos y LGBM + clima sobre el mismo split de prueba
    sn_m = save_split_preds(df, bundle["idx_test"], te_sub["lag_168"].fillna(0.0).to_numpy(), preds_dir / "seasonal_naive.parquet")
    grp_prom = tr_sub.groupby(["station_id", "hora", "dia_semana"])["demanda"].mean()
    prom_pred = te_sub.set_index(["station_id", "hora", "dia_semana"]).index.map(grp_prom).to_numpy(dtype=float)
    prom_pred = np.where(np.isnan(prom_pred), float(tr_sub["demanda"].mean()), prom_pred)
    pr_m = save_split_preds(df, bundle["idx_test"], prom_pred, preds_dir / "promedio_historico.parquet")
    log.info("seasonal_naive=%s | promedio_historico=%s", sn_m, pr_m)

    df_lgb_c = pd.concat([df_lgb, df[WEATHER_COLS].reset_index(drop=True)], axis=1)
    feats_c = feats + WEATHER_COLS
    tr_c, va_c, te_c = df_lgb_c.iloc[bundle["idx_train"]], df_lgb_c.iloc[bundle["idx_valid"]], df_lgb_c.iloc[bundle["idx_test"]]
    model_c = lgb.LGBMRegressor(
        objective="poisson", n_estimators=600, learning_rate=0.05, num_leaves=63,
        subsample_for_bin=200000, random_state=42, n_jobs=-1, verbose=-1,
    )
    model_c.fit(
        tr_c[feats_c], tr_c["demanda"], eval_set=[(va_c[feats_c], va_c["demanda"])],
        categorical_feature=["station_id"], callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    tm_c = save_split_preds(df, bundle["idx_test"], model_c.predict(te_c[feats_c]), preds_dir / "lgbm_lags_clima.parquet")
    log.info("lgbm_lags_clima | TEST=%s", tm_c)


# ---------------------------------------------------------------------------
# Ensamble, segmentos y exportación
# ---------------------------------------------------------------------------
def load_aligned(folder: Path, models: list[str]) -> pd.DataFrame:
    base = None
    for m in models:
        d = pd.read_parquet(folder / f"{m}.parquet").copy()
        d["estacion"] = d["estacion"].astype(str)
        d = d.rename(columns={"yhat": m})
        if base is None:
            base = d[["estacion", "ts", "demanda", m]]
        else:
            base = base.merge(d[["estacion", "ts", m]], on=["estacion", "ts"], how="inner")
    return base


def optimize_ensemble(valid_dir: Path, preds_dir: Path) -> tuple[dict[str, float], int]:
    candidates = ["lgbm_lags", "gru_lags_clima", "tcn_lags_clima"]
    avail = [m for m in candidates if (valid_dir / f"{m}.parquet").exists() and (preds_dir / f"{m}.parquet").exists()]
    if not avail:
        raise RuntimeError("No hay predicciones disponibles en preds_valid/ y preds/ para construir el ensamble.")

    va_df = load_aligned(valid_dir, avail)
    te_df = load_aligned(preds_dir, avail)
    p_va, y_va = va_df[avail].to_numpy(dtype=float), va_df["demanda"].to_numpy(dtype=float)
    p_te, y_te = te_df[avail].to_numpy(dtype=float), te_df["demanda"].to_numpy(dtype=float)

    res = minimize(
        lambda w: metricas(y_va, p_va @ np.asarray(w))["Poisson"],
        x0=np.ones(len(avail)) / len(avail),
        bounds=[(0.0, 1.0)] * len(avail),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    weights = {m: round(float(w), 4) for m, w in zip(avail, res.x)}
    ens_va = p_va @ res.x
    ens_te = p_te @ res.x
    log.info("Pesos óptimos (valid Poisson): %s", weights)
    log.info("Ensamble VALID=%s | TEST=%s", metricas(y_va, ens_va), metricas(y_te, ens_te))

    ens_out = te_df[["estacion", "ts", "demanda"]].copy()
    ens_out["yhat"] = ens_te
    ens_out.to_parquet(preds_dir / "ensamble_nn_lgbm.parquet", index=False)
    return weights, len(te_df)


def export_artifacts(
    bundle: dict,
    preds_dir: Path,
    models_dir: Path,
    export_dir: Path,
    weights: dict[str, float],
    test_rows: int,
    version: str,
) -> None:
    df = bundle["df"]
    export_dir.mkdir(parents=True, exist_ok=True)

    model_meta = {
        "ensamble_nn_lgbm": ("Ensamble (NN + LGBM)", "Cabeza (t)", "—", "Ganador global"),
        "lgbm_lags": ("Árboles (LightGBM)", "No", "—", "Baseline top"),
        "tcn_lags_clima": ("1D-CNN (TCN causal)", "Cabeza (t)", "105,457", "Red convolucional"),
        "gru_lags_clima": ("RNN (GRU 2 capas)", "Cabeza (t)", "60,929", "Red recurrente"),
        "lgbm_lags_clima": ("Árboles (LightGBM)", "Sí (t)", "—", "Referencia"),
        "gru_v2_clima_seq": ("RNN (GRU 2 capas)", "Secuencia 168 h", "122,513", "Sobreajuste"),
        "gru_lags": ("RNN (GRU 2 capas)", "No", "60,033", "Ablación"),
        "promedio_historico": ("Estadístico", "No", "—", "Baseline"),
        "seasonal_naive": ("Ingenuo (t-168h)", "No", "—", "Baseline"),
    }

    rows = []
    for p in sorted(glob.glob(str(preds_dir / "*.parquet"))):
        name = Path(p).stem
        d = pd.read_parquet(p)
        m = metricas(d["demanda"], d["yhat"])
        fam, cli, params, est = model_meta.get(name, ("Otro", "—", "—", "Experimento"))
        rows.append(
            {
                "modelo": name,
                "familia": fam,
                "clima": cli,
                "mae": round(m["MAE"], 4),
                "rmse": round(m["RMSE"], 4),
                "poisson": round(m["Poisson"], 4),
                "params": params,
                "estado": est,
            }
        )

    bench_df = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    nn_models = [m for m in ["tcn_lags_clima", "gru_lags_clima"] if m in bench_df["modelo"].values]
    best_nn = bench_df[bench_df["modelo"].isin(nn_models)].iloc[0]["modelo"]
    log.info("Mejor red neuronal pura: %s", best_nn)

    # 1. benchmarks.json
    bench_export = bench_df.to_dict(orient="records")
    for b in bench_export:
        if b["modelo"] == best_nn:
            b["estado"] = "En producción (NN)"
    (export_dir / "benchmarks.json").write_text(json.dumps(bench_export, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. segments.json
    d_all = pd.concat(
        [pd.read_parquet(p).assign(modelo=Path(p).stem) for p in sorted(glob.glob(str(preds_dir / "*.parquet")))],
        ignore_index=True,
    )
    d_all["estacion"] = d_all["estacion"].astype(str)
    clima_test = df.loc[(df["ts"] >= VALID_END) & (df["ts"] < TEST_END), ["ts", "precipitation_mm"]].drop_duplicates("ts")
    d_all = d_all.merge(clima_test, on="ts", how="left")
    d_all["lluvia"] = np.where(d_all["precipitation_mm"] >= 0.1, "Lluvia (≥ 0.1 mm)", "Seco (< 0.1 mm)")
    d_all["franja"] = np.where(d_all["ts"].dt.hour.isin([7, 8, 9, 17, 18, 19]), "Hora pico (7-9, 17-19)", "Fuera de pico")
    d_all["semana"] = np.where(d_all["ts"].dt.dayofweek >= 5, "Fin de semana", "Entre semana")

    ref_model = "lgbm_lags" if "lgbm_lags" in d_all["modelo"].values else best_nn
    ref = d_all[d_all["modelo"] == ref_model]
    terc = pd.qcut(ref.groupby("estacion")["demanda"].mean(), 3, labels=["Estación chica", "Estación mediana", "Estación grande"])
    d_all["tamano"] = d_all["estacion"].map(terc).astype(str)
    d_all["ae"] = (d_all["yhat"] - d_all["demanda"]).abs()

    seg_items = []
    for col, grp_label in [("lluvia", "Clima"), ("franja", "Franja"), ("semana", "Semana"), ("tamano", "Tamaño")]:
        piv = d_all.groupby([col, "modelo"])["ae"].mean().unstack("modelo")
        for seg_name, row in piv.iterrows():
            lgb_v = float(row.get("lgbm_lags", row[best_nn]))
            nn_v = float(row[best_nn])
            seg_items.append(
                {
                    "grupo": grp_label,
                    "segmento": str(seg_name),
                    "lgbm_lags": round(lgb_v, 4),
                    "gru_lags_clima": round(nn_v, 4),
                    "ensamble": round(float(row.get("ensamble_nn_lgbm", nn_v)), 4),
                    "delta": round(nn_v - lgb_v, 4),
                }
            )
    (export_dir / "segments.json").write_text(
        json.dumps(
            {
                "nota": f"Resultados reales en test ({VALID_END.strftime('%Y-%m')} → {(TEST_END - pd.Timedelta(hours=1)).strftime('%Y-%m')}, n={test_rows:,}). Comparando lgbm_lags vs. {best_nn}.",
                "best_nn": best_nn,
                "items": seg_items,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. scaler.json (solo train, sin fuga)
    train_mask = df["ts"] < TRAIN_END
    scaler_info = {
        "weather_cols": WEATHER_COLS,
        "mean": {c: float(df.loc[train_mask, c].mean()) for c in WEATHER_COLS},
        "std": {c: float(df.loc[train_mask, c].std() or 1.0) for c in WEATHER_COLS},
    }
    (export_dir / "scaler.json").write_text(json.dumps(scaler_info, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. stations.json
    df_tr = df[train_mask].copy()
    df_tr["is_wknd"] = df_tr["dia_semana"] >= 5
    st_means = df_tr.groupby("estacion")["demanda"].mean()
    terc_tr = pd.qcut(st_means, 3, labels=["chica", "mediana", "grande"])
    stations_export = []
    for sid, st_name in enumerate(bundle["stations"]):
        sub_s = df_tr[df_tr["estacion"] == st_name]
        wkd = sub_s[~sub_s["is_wknd"]].groupby("hora")["demanda"].mean().reindex(range(24), fill_value=0.0).round(2).tolist()
        wkn = sub_s[sub_s["is_wknd"]].groupby("hora")["demanda"].mean().reindex(range(24), fill_value=0.0).round(2).tolist()
        stations_export.append(
            {
                "id": str(st_name),
                "station_idx": int(sid),
                "nombre": f"Estación {st_name}",
                "base": round(float(st_means[st_name]), 2),
                "tamano": str(terc_tr[st_name]),
                "profile_weekday": wkd,
                "profile_weekend": wkn,
            }
        )
    stations_export.sort(key=lambda x: x["base"], reverse=True)
    (export_dir / "stations.json").write_text(json.dumps(stations_export, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. metadata.json
    best_row = bench_df.iloc[0].to_dict()
    nn_row = bench_df[bench_df["modelo"] == best_nn].iloc[0].to_dict()
    meta_export = {
        "active_model": best_nn,
        "best_overall": best_row["modelo"],
        "version": version,
        "artifact_mode": "production",
        "ensemble_weights": weights,
        "nn_mae": nn_row["mae"],
        "nn_rmse": nn_row["rmse"],
        "nn_poisson": nn_row["poisson"],
        "train_range": f"{df['ts'].min().strftime('%Y-%m')} → {(TRAIN_END - pd.Timedelta(hours=1)).strftime('%Y-%m')}",
        "valid_range": f"{TRAIN_END.strftime('%Y-%m')} → {(VALID_END - pd.Timedelta(hours=1)).strftime('%Y-%m')}",
        "test_range": f"{VALID_END.strftime('%Y-%m')} → {(TEST_END - pd.Timedelta(hours=1)).strftime('%Y-%m')}",
        "horizon_hours": 24,
        "seq_len_hours": 168,
        "n_stations": len(bundle["stations"]),
        "test_rows": int(test_rows),
        "loss": "PoissonNLLLoss",
        "hardware": "GTX 1650 (4 GB VRAM · FP16)",
    }
    (export_dir / "metadata.json").write_text(json.dumps(meta_export, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Exportar y validar ONNX
    export_m = build_model(best_nn, n_stations=len(bundle["stations"]))
    export_m.load_state_dict(torch.load(models_dir / f"{best_nn}.pt", map_location="cpu", weights_only=True))
    export_m.eval()

    dummy_seq = torch.zeros(1, 168, 5, dtype=torch.float32)
    dummy_cov = torch.zeros(1, 16, dtype=torch.float32)
    dummy_sid = torch.zeros(1, dtype=torch.long)

    onnx_path = export_dir / "model.onnx"
    torch.onnx.export(
        export_m,
        (dummy_seq, dummy_cov, dummy_sid),
        str(onnx_path),
        input_names=["seq", "cov", "station_id"],
        output_names=["pred"],
        dynamic_axes={"seq": {0: "batch"}, "cov": {0: "batch"}, "station_id": {0: "batch"}, "pred": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    log.info("ONNX exportado: %s (%.1f KB)", onnx_path, onnx_path.stat().st_size / 1024.0)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        out = sess.run(
            ["pred"],
            {
                "seq": np.zeros((24, 168, 5), dtype=np.float32),
                "cov": np.zeros((24, 16), dtype=np.float32),
                "station_id": np.zeros((24,), dtype=np.int64),
            },
        )[0]
        assert out.shape == (24,) and np.all(np.isfinite(out)), f"Salida ONNX inválida: {out.shape}"
        log.info("Validación ONNX Runtime OK (batch 24h -> min=%.3f, max=%.3f)", float(out.min()), float(out.max()))
    except ImportError:
        log.warning("onnxruntime no instalado localmente; se omite prueba de inferencia CPU.")


# ---------------------------------------------------------------------------
# CLI principal
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline consolidado de producción — ECOBICI Demanda Horaria")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "ecobici_top100.parquet")
    p.add_argument("--models", choices=["all", "tcn", "gru", "lgbm"], default="all")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--version", type=str, default="v1.1.0")
    p.add_argument("--export-dir", type=Path, default=ROOT / "export" / "demanda_nn" / "current")
    p.add_argument("--skip-train", action="store_true", help="Reutiliza checkpoints/predicciones existentes y solo evalúa + exporta.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    models_dir = ROOT / "models"
    preds_dir = ROOT / "data" / "preds"
    valid_dir = ROOT / "data" / "preds_valid"
    for d in (models_dir, preds_dir, valid_dir, args.export_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_prepared_arrays(args.data)
    df = bundle["df"]
    log.info("Dataset cargado: %s filas | %d estaciones | device=%s", f"{len(df):,}", len(bundle["stations"]), device)

    if not args.skip_train:
        targets = ["gru_lags_clima", "tcn_lags_clima"] if args.models == "all" else (
            ["tcn_lags_clima"] if args.models == "tcn" else (["gru_lags_clima"] if args.models == "gru" else [])
        )
        for name in targets:
            ckpt = models_dir / f"{name}.pt"
            model = train_pytorch_model(
                name=name,
                bundle=bundle,
                ckpt_path=ckpt,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
                num_workers=args.num_workers,
            )
            va_p = predict_pytorch(model, bundle, bundle["idx_valid"], device, args.batch_size, args.num_workers)
            te_p = predict_pytorch(model, bundle, bundle["idx_test"], device, args.batch_size, args.num_workers)
            vm = save_split_preds(df, bundle["idx_valid"], va_p, valid_dir / f"{name}.parquet")
            tm = save_split_preds(df, bundle["idx_test"], te_p, preds_dir / f"{name}.parquet")
            log.info("%s | VALID=%s | TEST=%s", name, vm, tm)

        if args.models in ("all", "lgbm"):
            train_and_eval_lgbm(bundle, valid_dir, preds_dir)
    else:
        log.info("Modo --skip-train activo: usando predicciones y checkpoints existentes.")

    weights, test_rows = optimize_ensemble(valid_dir, preds_dir)
    export_artifacts(
        bundle=bundle,
        preds_dir=preds_dir,
        models_dir=models_dir,
        export_dir=args.export_dir,
        weights=weights,
        test_rows=test_rows,
        version=args.version,
    )
    log.info("Pipeline completado correctamente. Artefactos listos en %s", args.export_dir)


if __name__ == "__main__":
    main()
