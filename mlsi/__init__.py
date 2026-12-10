"""Biblioteca do curso Machine Learning e Segmentação de Imagens (2026)."""

from . import dados, metricas, verificar, visual
from .dados import (CLASSES_EUROSAT, RECORTE_AGUA_DA_AULA, RECORTE_DA_AULA, iterar, iterar_agua, ler_agua, ler_eurosat,
                    ler_recorte, particoes_eurosat, recortes, recortes_agua)
from .metricas import Placar, avaliar, avaliar_agua, medir


def __getattr__(nome):
    # mlsi.treino precisa do PyTorch: só é importado quando se usa (o Dia 1 corre sem PyTorch).
    if nome == "treino":
        import importlib

        return importlib.import_module(".treino", __name__)
    raise AttributeError(f"module 'mlsi' has no attribute {nome!r}")
