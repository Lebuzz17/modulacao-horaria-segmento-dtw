"""
Construção de perfis de desvio horário por segmento e por cluster.

Perfil de desvio para cliente i na hora h:
    d_{i,h} = (FLAT_i - Consumo_{i,h}) / V_i

Onde V_i é o volume médio horário do cliente. Normalização por volume permite
agregar clientes de tamanhos diferentes no mesmo perfil.

Perfil de segmento:
    δ_{s,h} = média sobre clientes do segmento de d_{i,h}

Sazonalidade: separa em "seco" (mai-out) e "úmido" (nov-abr) conforme CCEE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _classify_season(month: int) -> str:
    return "umido" if month in [11, 12, 1, 2, 3, 4] else "seco"


def calcular_desvio_horario(
    consumo_df: pd.DataFrame,
    clients_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula desvio normalizado d_{i,h} = (FLAT - C_h) / V para cada cliente, hora.

    consumo_df: long-format com colunas (timestamp, client_id, consumo_mwh)
    clients_df: (client_id, segmento, submercado, volume_mwh)

    Retorna DataFrame com (client_id, timestamp, desvio_norm, hora, month, season, segmento, submercado).
    """
    df = consumo_df.merge(clients_df, on="client_id")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["month"] = df["timestamp"].dt.month
    df["hour"] = df["timestamp"].dt.hour
    df["season"] = df["month"].apply(_classify_season)

    # FLAT por cliente, por mês (média horária do consumo no mês)
    flat = df.groupby(["client_id",
                       df["timestamp"].dt.to_period("M")])["consumo_mwh"].transform("mean")
    df["flat"] = flat
    df["desvio_norm"] = (df["flat"] - df["consumo_mwh"]) / df["volume_mwh"]
    return df


def perfis_segmento_submercado_sazonalidade(
    desvio_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula perfil médio δ_{s,sub,season,h} para cada (segmento, submercado, sazonalidade, hora).

    Retorna DataFrame com índice (segmento, submercado, season) × colunas h=0..23.
    """
    agg = desvio_df.groupby(["segmento", "submercado", "season", "hour"])["desvio_norm"].mean()
    perfis = agg.unstack("hour")
    return perfis


def perfis_segmento(desvio_df: pd.DataFrame) -> pd.DataFrame:
    """
    Versão simplificada: perfil por (segmento, sazonalidade), agregando submercados.
    """
    agg = desvio_df.groupby(["segmento", "season", "hour"])["desvio_norm"].mean()
    return agg.unstack("hour")


def perfil_individual_cliente(
    desvio_df: pd.DataFrame,
    client_id: str,
    season: str = "seco",
) -> np.ndarray:
    """
    Extrai o perfil horário (24 valores) de um cliente específico em uma sazonalidade.

    Útil como input para clustering DTW.
    """
    mask = (desvio_df["client_id"] == client_id) & (desvio_df["season"] == season)
    return desvio_df.loc[mask].groupby("hour")["desvio_norm"].mean().values


def matriz_perfis_clientes(desvio_df: pd.DataFrame, season: str = "seco") -> tuple[np.ndarray, list]:
    """
    Constrói matriz (n_clientes × 24) com perfis individuais para clustering.

    Retorna (matriz, lista de client_ids na mesma ordem).
    """
    pivot = (desvio_df[desvio_df["season"] == season]
             .groupby(["client_id", "hour"])["desvio_norm"].mean()
             .unstack("hour"))
    pivot = pivot.dropna()  # tira clientes com hora faltante
    return pivot.values, pivot.index.tolist()


if __name__ == "__main__":
    import os
    if not os.path.exists("data/consumo_clientes.parquet"):
        from src.synth_data import (generate_clients, generate_consumo_clientes,
                                     generate_pld_historico)
        clients = generate_clients()
        consumo = generate_consumo_clientes(clients)
    else:
        clients = pd.read_csv("data/clients.csv")
        consumo = pd.read_csv("data/consumo_clientes.csv", parse_dates=["timestamp"])

    print(f"Clientes: {len(clients)}")
    print(f"Consumo: {len(consumo):,} linhas")

    print("\nCalculando desvio horário normalizado...")
    desvio = calcular_desvio_horario(consumo, clients)
    print(f"  Linhas: {len(desvio):,}")
    print(f"  desvio_norm describe:")
    print(desvio["desvio_norm"].describe().round(4))

    print("\n=== Perfil por segmento × sazonalidade (8h ao meio-dia, em desvio_norm) ===")
    perfis_seg = perfis_segmento(desvio)
    print(perfis_seg.iloc[:, [8, 12, 18]].round(4))

    print("\n=== Perfil por segmento × submercado × sazonalidade — primeira linha ===")
    perfis_full = perfis_segmento_submercado_sazonalidade(desvio)
    print(perfis_full.head(3).round(4))
