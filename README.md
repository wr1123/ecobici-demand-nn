# Pronóstico Horario de Demanda ECOBICI (Redes Neuronales vs. LightGBM)

Pronóstico de demanda por hora en PyTorch usando variables climáticas de Open-Meteo, comparado contra LightGBM y *baselines* temporales.

## Estructura
- `src/`: carga de datos, datasets de series de tiempo, modelos PyTorch y evaluación.
- `notebooks/`: exploración, experimentos y gráficas comparativas.
- `configs/`: hiperparámetros (ventanas, *batch size*, *mixed precision* para 4 GB VRAM).
- `data/`: parquets locales (ignorado en Git).
- `models/`: checkpoints y modelos exportados (ignorado en Git).
- `reports/`: tablas de métricas y figuras finales.
