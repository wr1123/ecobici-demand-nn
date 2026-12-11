"""Conexión directa a Garage S3 (vía túnel SSH) y extracción del dataset horario."""
import os
import re
from pathlib import Path
import duckdb
import pandas as pd

GOLD_URI = "s3://gold/ecobici/hist/demanda_hora.parquet"
TRAIN_END = "2026-04-01"
N_STATIONS = 100
WEATHER_COLS = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_kmh",
    "pm10",
    "pm2_5",
    "us_aqi",
]


def load_env(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_connection() -> duckdb.DuckDBPyConnection:
    load_env()
    endpoint = re.sub(r"^https?://", "", os.environ["S3_ENDPOINT"])
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(
        f"""
        CREATE OR REPLACE SECRET garage_s3 (
            TYPE S3,
            KEY_ID '{os.environ["LAKE_KEY_ID"]}',
            SECRET '{os.environ["LAKE_KEY_SECRET"]}',
            ENDPOINT '{endpoint}',
            URL_STYLE 'path',
            USE_SSL false,
            REGION 'garage'
        );
        """
    )
    return con


def fetch_top_stations_hourly(out_path: Path = Path("data/ecobici_top100.parquet")) -> pd.DataFrame:
    con = get_connection()
    weather_sql = ", ".join(WEATHER_COLS)
    df = con.execute(
        f"""
        WITH top_est AS (
            SELECT estacion
            FROM (
                SELECT estacion, SUM(demanda) AS total_d, MIN(ts) AS first_ts
                FROM read_parquet('{GOLD_URI}')
                WHERE ts < TIMESTAMP '{TRAIN_END}'
                GROUP BY 1
            )
            WHERE first_ts <= TIMESTAMP '2024-11-01'
            ORDER BY total_d DESC
            LIMIT {N_STATIONS}
        )
        SELECT d.estacion, d.ts, d.hora, d.dia_semana, d.demanda, {weather_sql}
        FROM read_parquet('{GOLD_URI}') d
        INNER JOIN top_est t USING (estacion)
        ORDER BY d.estacion, d.ts
        """
    ).df()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


if __name__ == "__main__":
    df = fetch_top_stations_hourly()
    print(f"OK -> {df.shape[0]:,} filas x {df.shape[1]} cols | {df['ts'].min()} .. {df['ts'].max()}")
    print("Estaciones:", df["estacion"].nunique(), "| Nulos por columna:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string() or "  Ninguno")
