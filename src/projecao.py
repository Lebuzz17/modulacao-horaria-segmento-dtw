"""
Aplica perfis × volume × PLD para prever modulação por cliente.

Lógica:
    M̂_{i,h} = δ_{s_i, h} · V_i · PLD_h

Onde s_i é o segmento (ou cluster) do cliente i.

Agregação mensal: soma sobre todas as horas do mês.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def projetar_modulacao_cliente(
    perfil: np.ndarray,
    volume_mwh: float,
    pld_horario: np.ndarray,
) -> np.ndarray:
    """
    perfil: (24,) desvio normalizado por hora-do-dia
    volume_mwh: volume médio horário do cliente
    pld_horario: (24,) PLD em R$/MWh por hora-do-dia

    Retorna: (24,) modulação em R$/h prevista
    """
    return perfil * volume_mwh * pld_horario


def projetar_modulacao_mensal(
    perfil: np.ndarray,
    volume_mwh: float,
    pld_horario: np.ndarray,
    n_dias: int = 30,
) -> float:
    """
    Modulação esperada para o mês: 24-h profile × n_dias.
    """
    mod_h = projetar_modulacao_cliente(perfil, volume_mwh, pld_horario)
    return float(mod_h.sum() * n_dias)


def projetar_book_mensal(
    clients_df: pd.DataFrame,
    perfis_seg: pd.DataFrame,
    pld_scenarios_mes: dict,
    season: str = "seco",
    n_dias: int = 30,
) -> pd.DataFrame:
    """
    Projeta modulação P25/P50/P75 para todos os clientes de um book.

    perfis_seg: DataFrame indexado por (segmento, season) com colunas 0..23
    pld_scenarios_mes: dict {percentil: array(24,)} para o mês alvo
    season: 'seco' ou 'umido'

    Retorna DataFrame (client_id × percentil) com modulação prevista em R$.
    """
    rows = []
    for _, row in clients_df.iterrows():
        seg = row["segmento"]
        v = row["volume_mwh"]

        try:
            perfil = perfis_seg.loc[(seg, season)].values
        except KeyError:
            # segmento sem perfil → modulação zero
            rows.append({"client_id": row["client_id"], "P25": 0, "P50": 0, "P75": 0})
            continue

        out = {"client_id": row["client_id"]}
        for p in ["P25", "P50", "P75"]:
            pld = np.array(pld_scenarios_mes[p])
            out[p] = projetar_modulacao_mensal(perfil, v, pld, n_dias=n_dias)
        rows.append(out)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import json
    import os
    from src.perfis import calcular_desvio_horario, perfis_segmento

    if os.path.exists("data/clients.csv"):
        clients = pd.read_csv("data/clients.csv")
        consumo = pd.read_csv("data/consumo_clientes.csv", parse_dates=["timestamp"])
        with open("data/pld_scenarios.json") as f:
            scenarios = {k: {p: np.array(v) for p, v in pcts.items()}
                         for k, pcts in json.load(f).items()}
    else:
        from src.synth_data import (generate_clients, generate_consumo_clientes,
                                     generate_pld_scenarios)
        clients = generate_clients()
        consumo = generate_consumo_clientes(clients)
        scenarios = generate_pld_scenarios()

    print(f"Calculando perfis...")
    desvio = calcular_desvio_horario(consumo, clients)
    perfis_seg = perfis_segmento(desvio)

    print(f"\nProjetando modulação para 2026-07 (mês seco)...")
    pld_jul = scenarios["2026-07"]
    proj = projetar_book_mensal(clients, perfis_seg, pld_jul, season="seco", n_dias=31)

    print(f"\nResumo por percentil (R$):")
    print(f"  P25 total: {proj['P25'].sum():>15,.0f}")
    print(f"  P50 total: {proj['P50'].sum():>15,.0f}")
    print(f"  P75 total: {proj['P75'].sum():>15,.0f}")

    by_seg = proj.merge(clients[["client_id", "segmento"]], on="client_id") \
                 .groupby("segmento")[["P25", "P50", "P75"]].sum()
    print(f"\nPor segmento:")
    print(by_seg.round(0))
