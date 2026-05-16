"""
Backtest out-of-sample do modelo de perfis.

Split: 80% dos clientes para construir os perfis, 20% para validar.

Métricas:
- MAE (R$/MWh por cliente): erro absoluto médio
- Bias: viés médio (M̂ - M_real)
- R²: 1 - SS_res / SS_tot (out-of-sample, pode ser negativo se modelo pior que média)

Compara configurações:
- Segmento × submercado + Histórico (FLAT do book observado)
- Segmento × submercado + P25 / P50 / P75 de cenários
- Cluster DTW + P50
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    config: str
    mae: float
    bias: float
    r2: float
    n: int


def split_clientes(clients_df: pd.DataFrame, frac_train: float = 0.8,
                   seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split por cliente, estratificado por segmento."""
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []
    for seg, group in clients_df.groupby("segmento"):
        idx = group.index.tolist()
        rng.shuffle(idx)
        cut = int(len(idx) * frac_train)
        train_idx.extend(idx[:cut])
        test_idx.extend(idx[cut:])
    return clients_df.loc[train_idx], clients_df.loc[test_idx]


def modulacao_realizada_cliente_mes(
    consumo_df: pd.DataFrame,
    pld_df: pd.DataFrame,
    clients_df: pd.DataFrame,
    month: pd.Period,
) -> pd.Series:
    """
    Calcula modulação realizada por cliente para um mês específico.

    M_real_{i} = Σ_h (FLAT_i - C_{i,h}) × PLD_h

    Retorna Series indexada por client_id.
    """
    cdf = consumo_df.copy()
    cdf["timestamp"] = pd.to_datetime(cdf["timestamp"])
    cdf = cdf[cdf["timestamp"].dt.to_period("M") == month].copy()

    # Garante PLD com mesmo índice
    pld_df = pld_df.copy()
    pld_df.index = pd.to_datetime(pld_df.index)
    pld_month = pld_df[pld_df.index.to_period("M") == month]

    # Identifica submercado por cliente
    sub_map = clients_df.set_index("client_id")["submercado"]
    pld_col_map = {"SE": "pld_se", "NE": "pld_ne", "SUL": "pld_sul", "NO": "pld_no"}

    out = []
    for client_id, sub_grupo in cdf.groupby("client_id"):
        sub = sub_map.get(client_id, "SE")
        pld_col = pld_col_map.get(sub, "pld_se")
        # alinha
        sub_grupo = sub_grupo.sort_values("timestamp").set_index("timestamp")
        pld_aligned = pld_month[pld_col].reindex(sub_grupo.index)
        if pld_aligned.isna().any():
            continue
        flat = sub_grupo["consumo_mwh"].mean()
        mod = ((flat - sub_grupo["consumo_mwh"]) * pld_aligned).sum()
        out.append({"client_id": client_id, "mod_real": mod})
    return pd.DataFrame(out).set_index("client_id")["mod_real"]


def metricas(y_pred: np.ndarray, y_real: np.ndarray, config: str) -> BacktestResult:
    """Calcula MAE/Bias/R² out-of-sample."""
    err = y_pred - y_real
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_real - y_real.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return BacktestResult(config=config, mae=mae, bias=bias, r2=r2, n=len(y_real))


def comparar_configs(
    y_real: np.ndarray,
    preds: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    preds: {config_name: y_pred array}
    Retorna DataFrame com métricas por config, ordenado por MAE crescente.
    """
    rows = []
    for name, y_pred in preds.items():
        r = metricas(y_pred, y_real, name)
        rows.append({"config": r.config, "MAE": r.mae, "bias": r.bias,
                     "R²": r.r2, "n": r.n})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


if __name__ == "__main__":
    import os
    import json
    from src.perfis import calcular_desvio_horario, perfis_segmento
    from src.projecao import projetar_book_mensal

    if not os.path.exists("data/clients.csv"):
        from src.synth_data import (generate_clients, generate_consumo_clientes,
                                     generate_pld_historico, generate_pld_scenarios)
        clients = generate_clients()
        consumo = generate_consumo_clientes(clients)
        pld_hist = generate_pld_historico()
        scenarios = generate_pld_scenarios()
    else:
        clients = pd.read_csv("data/clients.csv")
        consumo = pd.read_csv("data/consumo_clientes.csv", parse_dates=["timestamp"])
        pld_hist = pd.read_csv("data/pld_historico.csv", index_col=0, parse_dates=True)
        with open("data/pld_scenarios.json") as f:
            scenarios = {k: {p: np.array(v) for p, v in pcts.items()}
                         for k, pcts in json.load(f).items()}

    print("=== Backtest out-of-sample ===")
    train, test = split_clientes(clients, 0.8)
    print(f"  Train: {len(train)} clientes  |  Test: {len(test)} clientes")

    # Constrói perfis com TRAIN
    train_ids = set(train["client_id"])
    consumo_train = consumo[consumo["client_id"].isin(train_ids)]
    desvio_train = calcular_desvio_horario(consumo_train, train)
    perfis_train = perfis_segmento(desvio_train)

    # Modulação REAL no TEST (mês alvo: último mês disponível)
    last_month = pd.to_datetime(consumo["timestamp"]).max().to_period("M") - 1
    print(f"  Mês alvo (real): {last_month}")
    consumo_test = consumo[consumo["client_id"].isin(test["client_id"])]
    y_real = modulacao_realizada_cliente_mes(consumo_test, pld_hist, test, last_month)

    # Predição para o mesmo mês: usa cenários P25/P50/P75 + perfil do segmento
    # Mês alvo: mapeia para o mês equivalente nos cenários (mesma posição calendárica)
    month_alvo = f"2026-{last_month.month:02d}"
    if month_alvo not in scenarios:
        month_alvo = list(scenarios.keys())[0]
    season = "umido" if last_month.month in [11, 12, 1, 2, 3, 4] else "seco"
    n_dias = (last_month.end_time - last_month.start_time).days + 1
    proj = projetar_book_mensal(test, perfis_train,
                                 scenarios[month_alvo], season=season, n_dias=n_dias)
    proj = proj.set_index("client_id")

    # Alinha
    common = y_real.index.intersection(proj.index)
    y_real_arr = y_real.loc[common].values

    preds = {
        "Seg/sub + P25": proj.loc[common, "P25"].values,
        "Seg/sub + P50": proj.loc[common, "P50"].values,
        "Seg/sub + P75": proj.loc[common, "P75"].values,
    }

    # Adiciona benchmark: histórico (modulação do book como FLAT)
    book_mod_per_mwh = y_real_arr.sum() / test.loc[test["client_id"].isin(common), "volume_mwh"].sum()
    preds["Seg/sub + Hist (book médio)"] = (
        test.set_index("client_id").loc[common, "volume_mwh"].values *
        book_mod_per_mwh
    )

    df_metrics = comparar_configs(y_real_arr, preds)
    print("\n=== Métricas (R$ por cliente, n={}) ===".format(len(common)))
    print(df_metrics.round(2).to_string(index=False))
