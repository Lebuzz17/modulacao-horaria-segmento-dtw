"""
DTW (Dynamic Time Warping) e clustering hierárquico para perfis horários.

Implementação compacta para fins didáticos. Para produção, use `tslearn` ou `dtaidistance`.

DTW(x, y): distância entre duas séries x, y (mesmo comprimento ou diferente).
Permite alinhamento não-linear no tempo, capturando similaridade estrutural
mesmo com deslocamentos locais.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def dtw_distance(x: np.ndarray, y: np.ndarray, window: int | None = None) -> float:
    """
    DTW clássico, custo = |x_i - y_j| (distância L1 ponto-a-ponto).

    window: largura da banda de Sakoe-Chiba (None = sem restrição).
    Para perfis de 24h, window=3 a 6 é razoável (não permite deslocamentos absurdos).
    """
    n, m = len(x), len(y)
    if window is None:
        window = max(n, m)
    window = max(window, abs(n - m))

    # DP table com infinitos nas bordas
    INF = float("inf")
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, i - window)
        j_end = min(m, i + window)
        for j in range(j_start, j_end + 1):
            cost = abs(x[i - 1] - y[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    return D[n, m]


def dtw_distance_matrix(X: np.ndarray, window: int = 3) -> np.ndarray:
    """
    Matriz de distâncias DTW entre todas as séries em X.

    X: (n_samples, length) array.
    Retorna matriz (n_samples × n_samples) simétrica.
    """
    n = X.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_distance(X[i], X[j], window=window)
            D[i, j] = d
            D[j, i] = d
    return D


def cluster_dtw(
    X: np.ndarray,
    n_clusters: int = 5,
    window: int = 3,
    method: str = "ward",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Clustering hierárquico sobre matriz de distâncias DTW.

    Retorna (labels, distance_matrix). labels[i] ∈ {0, ..., n_clusters-1}.
    """
    D = dtw_distance_matrix(X, window=window)
    # condensa a matriz para formato esperado por linkage
    D_condensed = squareform(D, checks=False)
    Z = linkage(D_condensed, method=method)
    labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1  # 0-indexed
    return labels, D


def perfis_por_cluster(
    X: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """
    Centroide de cada cluster = média das séries no cluster.

    Retorna (n_clusters, length).
    """
    n_clusters = labels.max() + 1
    length = X.shape[1]
    centroids = np.zeros((n_clusters, length))
    for c in range(n_clusters):
        mask = labels == c
        if mask.sum() > 0:
            centroids[c] = X[mask].mean(axis=0)
    return centroids


if __name__ == "__main__":
    # Demonstração com séries sintéticas
    rng = np.random.default_rng(0)

    # 3 grupos: perfil A (pico de manhã), B (pico à noite), C (constante)
    n_per_group = 15
    X = []
    true_labels = []
    for g in range(3):
        for _ in range(n_per_group):
            if g == 0:  # pico manhã
                base = np.array([0.3, 0.3, 0.3, 0.3, 0.4, 0.6, 1.0, 1.3, 1.5, 1.4, 1.2, 1.0,
                                 0.8, 0.7, 0.6, 0.5, 0.5, 0.5, 0.6, 0.7, 0.8, 0.7, 0.5, 0.4])
            elif g == 1:  # pico noite
                base = np.array([0.5, 0.4, 0.3, 0.3, 0.3, 0.4, 0.5, 0.6, 0.7, 0.7, 0.7, 0.7,
                                 0.7, 0.8, 0.8, 0.9, 1.0, 1.2, 1.4, 1.5, 1.4, 1.2, 0.9, 0.6])
            else:  # constante
                base = np.ones(24)
            shift = rng.integers(-2, 3)
            shifted = np.roll(base, shift) + rng.normal(0, 0.05, 24)
            X.append(shifted)
            true_labels.append(g)
    X = np.array(X)
    true_labels = np.array(true_labels)

    print(f"Dataset: {X.shape}")
    print(f"True clusters: {n_per_group} cada de 3 grupos")

    print("\nDTW distance (par 0-1, mesmo grupo):", round(dtw_distance(X[0], X[1], window=3), 3))
    print("DTW distance (par 0-15, grupos diferentes):", round(dtw_distance(X[0], X[15], window=3), 3))

    print("\nRodando clustering DTW com n_clusters=3...")
    labels, D = cluster_dtw(X, n_clusters=3, window=3)
    print(f"Labels assignados: {np.bincount(labels)}")

    # Avalia: cada cluster real está concentrado em um cluster previsto?
    from collections import Counter
    print("\nMatriz de confusão (linha = grupo real, coluna = cluster previsto):")
    for g in range(3):
        c = Counter(labels[true_labels == g])
        print(f"  grupo {g}: {dict(c)}")
