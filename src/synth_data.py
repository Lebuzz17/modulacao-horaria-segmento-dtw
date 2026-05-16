"""
Gerador de dados sintéticos para o modelo de perfis de modulação por segmento.

Cria:
- 200 clientes em 8 segmentos sintéticos com perfis horários característicos
- Histórico de consumo horário de 18 meses
- PLD horário histórico
- Cenários de PLD forward (P25/P50/P75) para 12 meses futuros

Os 8 segmentos sintéticos foram desenhados para reproduzir as classes do problema real
(comercial diurno, industrial 24h, residencial noturno, etc.) sem nenhuma vinculação
a clientes reais.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# 8 segmentos sintéticos com perfis horários característicos (multiplicadores sobre FLAT)
SEGMENT_PROFILES = {
    "Comercial":      np.array([0.50, 0.48, 0.46, 0.45, 0.46, 0.55, 0.75, 1.05, 1.30, 1.45, 1.50, 1.50,
                                1.45, 1.50, 1.50, 1.45, 1.40, 1.30, 1.10, 0.85, 0.70, 0.60, 0.55, 0.52]),
    "Industrial":     np.array([0.95, 0.95, 0.96, 0.96, 0.96, 0.97, 1.00, 1.05, 1.10, 1.10, 1.08, 1.05,
                                1.00, 1.05, 1.08, 1.10, 1.05, 0.90, 0.85, 0.95, 1.00, 1.02, 1.00, 0.97]),
    "Residencial":    np.array([0.85, 0.78, 0.75, 0.75, 0.78, 0.85, 1.00, 1.15, 1.10, 1.00, 0.95, 0.95,
                                1.00, 1.00, 0.95, 0.90, 0.90, 1.00, 1.20, 1.40, 1.45, 1.35, 1.15, 0.95]),
    "Hospital":       np.array([0.88, 0.85, 0.85, 0.85, 0.88, 0.92, 1.05, 1.15, 1.20, 1.20, 1.20, 1.18,
                                1.15, 1.15, 1.10, 1.08, 1.05, 1.05, 1.00, 0.98, 0.95, 0.92, 0.90, 0.88]),
    "Supermercado":   np.array([0.45, 0.42, 0.40, 0.40, 0.45, 0.60, 0.85, 1.10, 1.35, 1.45, 1.50, 1.50,
                                1.45, 1.50, 1.50, 1.45, 1.40, 1.35, 1.25, 1.10, 0.90, 0.75, 0.60, 0.50]),
    "Hotelaria":      np.array([0.90, 0.85, 0.82, 0.80, 0.82, 0.90, 1.10, 1.20, 1.15, 1.05, 1.00, 1.05,
                                1.10, 1.05, 1.00, 0.95, 0.95, 1.00, 1.10, 1.20, 1.15, 1.05, 1.00, 0.95]),
    "Educacional":    np.array([0.35, 0.30, 0.28, 0.28, 0.30, 0.40, 0.65, 1.10, 1.50, 1.65, 1.70, 1.65,
                                1.55, 1.60, 1.55, 1.40, 1.10, 0.80, 0.70, 0.60, 0.50, 0.40, 0.35, 0.32]),
    "Telecom":        np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
                                1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
}

# Volume médio típico por segmento (MWh/h)
SEGMENT_AVG_VOLUME = {
    "Comercial": 40, "Industrial": 60, "Residencial": 35, "Hospital": 55,
    "Supermercado": 80, "Hotelaria": 15, "Educacional": 12, "Telecom": 35,
}

# Sazonalidade seco/úmido — leve diferença entre estações
SEASON_FACTOR = {"seco": 1.05, "umido": 0.98}  # multiplicador no perfil

SUBMERCADOS = ["SE", "NE", "SUL", "NO"]
N_CLIENTS = 200


def _classify_season(month: int) -> str:
    """Convenção CCEE: úmido = nov a abr, seco = mai a out."""
    return "umido" if month in [11, 12, 1, 2, 3, 4] else "seco"


def generate_clients(n: int = N_CLIENTS, seed: int = SEED) -> pd.DataFrame:
    """Cria DataFrame de clientes sintéticos: id, segmento, submercado, volume médio."""
    rng = np.random.default_rng(seed)
    segments = list(SEGMENT_PROFILES.keys())

    rows = []
    for i in range(n):
        seg = rng.choice(segments, p=[0.18, 0.15, 0.20, 0.10, 0.08, 0.07, 0.10, 0.12])
        # Volume sorteado em torno do volume típico do segmento, com dispersão log-normal
        base_v = SEGMENT_AVG_VOLUME[seg]
        v = base_v * np.exp(rng.normal(0, 0.4))
        sub = rng.choice(SUBMERCADOS, p=[0.75, 0.12, 0.08, 0.05])
        rows.append({"client_id": f"C{i:04d}", "segmento": seg,
                     "submercado": sub, "volume_mwh": round(v, 2)})
    return pd.DataFrame(rows)


def generate_consumo_clientes(
    clients_df: pd.DataFrame,
    start: str = "2024-07-01",
    end: str = "2026-01-01",
    seed: int = SEED + 1,
) -> pd.DataFrame:
    """
    Gera consumo horário de cada cliente para o período.

    Aplica o perfil do segmento + sazonalidade + ruído lognormal por cliente.
    Saída: long-format (client_id, timestamp, consumo_mwh).
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, end=end, freq="h", inclusive="left")

    pieces = []
    for _, row in clients_df.iterrows():
        seg = row["segmento"]
        profile = SEGMENT_PROFILES[seg]
        base_v = row["volume_mwh"]

        # gera vector horário
        consumo = np.zeros(len(index))
        for i, ts in enumerate(index):
            h = ts.hour
            season = _classify_season(ts.month)
            season_mult = SEASON_FACTOR[season]
            # ruído lognormal individual + correlação na hora
            noise = np.exp(rng.normal(0, 0.10))
            consumo[i] = base_v * profile[h] * season_mult * noise

        df = pd.DataFrame({
            "timestamp": index,
            "client_id": row["client_id"],
            "consumo_mwh": consumo,
        })
        pieces.append(df)

    return pd.concat(pieces, ignore_index=True)


def generate_pld_historico(
    start: str = "2024-07-01",
    end: str = "2026-01-01",
    seed: int = SEED + 2,
) -> pd.DataFrame:
    """PLD horário sintético por submercado."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, end=end, freq="h", inclusive="left")

    # Perfil intradiário PLD
    hourly = np.array([0.50, 0.45, 0.42, 0.42, 0.45, 0.55, 0.75, 0.95, 1.15, 1.30, 1.40, 1.45,
                       1.45, 1.45, 1.40, 1.35, 1.30, 1.40, 1.55, 1.45, 1.20, 1.00, 0.75, 0.55])
    hourly = hourly / hourly.mean()

    # Base mensal por submercado (R$/MWh)
    base_mensal = {
        "SE": {1: 90, 2: 120, 3: 160, 4: 170, 5: 190, 6: 230,
               7: 250, 8: 240, 9: 210, 10: 180, 11: 150, 12: 110},
        "NE": {1: 75, 2: 100, 3: 135, 4: 145, 5: 165, 6: 205,
               7: 225, 8: 215, 9: 185, 10: 155, 11: 125, 12: 95},
        "SUL": {1: 95, 2: 125, 3: 165, 4: 175, 5: 195, 6: 235,
                7: 255, 8: 245, 9: 215, 10: 185, 11: 155, 12: 115},
        "NO":  {1: 80, 2: 105, 3: 140, 4: 150, 5: 170, 6: 210,
                7: 230, 8: 220, 9: 190, 10: 160, 11: 130, 12: 100},
    }

    cols = {}
    for sub in SUBMERCADOS:
        plds = np.zeros(len(index))
        for i, ts in enumerate(index):
            base = base_mensal[sub][ts.month]
            noise = np.exp(rng.normal(0, 0.12))
            plds[i] = np.clip(base * hourly[ts.hour] * noise, 60, 700)
        cols[f"pld_{sub.lower()}"] = plds

    df = pd.DataFrame(cols, index=index)
    df.index.name = "timestamp"
    return df


def generate_pld_scenarios(
    submercado: str = "SE",
    months: list[str] | None = None,
    seed: int = SEED + 3,
) -> dict:
    """
    Cenários P25/P50/P75 horários por mês para horizonte futuro.

    Retorna dict {mes: {percentil: array(24,)}} — perfil horário típico do mês × percentil.
    Para uso em projeção: aplicar ao perfil de desvio (que é por hora) e somar volumes.
    """
    if months is None:
        months = [f"2026-{m:02d}" for m in range(1, 13)]

    rng = np.random.default_rng(seed)
    base_mensal = {
        "SE": {1: 90, 2: 120, 3: 160, 4: 170, 5: 190, 6: 230,
               7: 250, 8: 240, 9: 210, 10: 180, 11: 150, 12: 110},
    }[submercado]
    hourly = np.array([0.50, 0.45, 0.42, 0.42, 0.45, 0.55, 0.75, 0.95, 1.15, 1.30, 1.40, 1.45,
                       1.45, 1.45, 1.40, 1.35, 1.30, 1.40, 1.55, 1.45, 1.20, 1.00, 0.75, 0.55])
    hourly /= hourly.mean()

    out = {}
    for ym in months:
        month = int(ym.split("-")[1])
        base = base_mensal[month]
        # Amostra 400 cenários e tira percentis horários
        scenarios = np.zeros((400, 24))
        for s in range(400):
            level_shock = np.exp(rng.normal(0, 0.30))
            for h in range(24):
                scenarios[s, h] = base * hourly[h] * level_shock * np.exp(rng.normal(0, 0.10))
        out[ym] = {
            "P25": np.percentile(scenarios, 25, axis=0),
            "P50": np.percentile(scenarios, 50, axis=0),
            "P75": np.percentile(scenarios, 75, axis=0),
        }
    return out


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)

    print("Gerando 200 clientes em 8 segmentos sintéticos...")
    clients = generate_clients()
    clients.to_csv("data/clients.csv", index=False)
    print(f"  Distribuição: {clients['segmento'].value_counts().to_dict()}")

    print("\nGerando consumo horário (18 meses, 200 clientes)...")
    consumo = generate_consumo_clientes(clients)
    consumo.to_csv("data/consumo_clientes.csv", index=False)
    print(f"  Linhas: {len(consumo):,}")

    print("\nGerando PLD histórico...")
    pld_hist = generate_pld_historico()
    pld_hist.to_csv("data/pld_historico.csv")
    print(f"  Linhas: {len(pld_hist):,}")

    print("\nGerando cenários PLD forward (SE, 12 meses)...")
    scenarios = generate_pld_scenarios()
    import json
    with open("data/pld_scenarios.json", "w") as f:
        json.dump({k: {p: v.tolist() for p, v in pcts.items()}
                   for k, pcts in scenarios.items()}, f)
    print(f"  Meses: {list(scenarios.keys())}")
