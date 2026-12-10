"""Métricas de segmentação (campo vs. fundo) e avaliação numa partição inteira.

Convenção: `previsao` e `referencia` são arrays booleanos com a mesma forma;
True = campo. A referência do FTW é `mascara >= 1` (campo + fronteira).

As quatro métricas recebem as contagens (vp, fp, fn), e não as máscaras: assim
servem tanto para um recorte como para uma partição inteira (somando as contagens
de todos os recortes antes de dividir, como nos slides).
"""

import numpy as np
import pandas as pd


def contagens(previsao: np.ndarray, referencia: np.ndarray) -> tuple[int, int, int, int]:
    """Devolve (vp, fp, fn, vn): verdadeiros positivos, falsos positivos,
    falsos negativos e verdadeiros negativos, contados em píxeis."""
    p = np.asarray(previsao, bool)
    r = np.asarray(referencia, bool)
    # A FAZER: conta os píxeis de cada caso com operações lógicas (&, ~) e .sum()
    vp = fp = fn = vn = 0
    return vp, fp, fn, vn


def precisao(vp: int, fp: int, fn: int) -> float:
    """Dos píxeis a que chamámos campo, que fração é mesmo campo?"""
    raise NotImplementedError("A FAZER")


def sensibilidade(vp: int, fp: int, fn: int) -> float:
    """Dos píxeis que são campo, que fração encontrámos? (em inglês, recall)"""
    raise NotImplementedError("A FAZER")


def iou(vp: int, fp: int, fn: int) -> float:
    """Interseção sobre união: |P ∩ R| / |P ∪ R|."""
    raise NotImplementedError("A FAZER")


def dice(vp: int, fp: int, fn: int) -> float:
    """Dice: 2 |P ∩ R| / (|P| + |R|), a média harmónica da precisão e da sensibilidade."""
    raise NotImplementedError("A FAZER")


def resumo(vp: int, fp: int, fn: int, vn: int) -> dict:
    """Todas as métricas a partir das contagens."""
    return {
        "IoU": iou(vp, fp, fn),
        "Dice": dice(vp, fp, fn),
        "precisão": precisao(vp, fp, fn),
        "sensibilidade": sensibilidade(vp, fp, fn),
        "exatidão": (vp + vn) / max(vp + fp + fn + vn, 1),
    }


def medir(previsao: np.ndarray, referencia: np.ndarray, valido: np.ndarray | None = None) -> dict:
    """Métricas num só recorte. Se `valido` for dado, só contam os píxeis onde é True."""
    if valido is not None:
        previsao, referencia = np.asarray(previsao)[valido], np.asarray(referencia)[valido]
    return resumo(*contagens(previsao, referencia))


def avaliar(prever, particao: str = "val", limite: int | None = None, progresso: bool = True) -> dict:
    """Avalia uma regra numa partição inteira.

    `prever(a, b)` recebe as duas janelas de um recorte (arrays (4, 256, 256) em float32)
    e devolve um array booleano (256, 256), True = campo.

    As contagens são somadas sobre todos os recortes e só depois se calculam as métricas
    (IoU agregado, como nos slides). `limite` usa só os primeiros N recortes (para testar depressa).
    """
    from .dados import iterar, recortes

    n = len(recortes(particao)) if limite is None else limite
    tot = np.zeros(4, np.int64)
    itens = iterar(particao)
    if progresso:
        from tqdm.auto import tqdm

        itens = tqdm(itens, total=n, desc=f"a avaliar ({particao})", leave=False)
    for i, (_, _, a, b, m) in enumerate(itens):
        if i >= n:
            break
        tot += contagens(prever(a, b), m >= 1)
    out = resumo(*map(int, tot))
    out["recortes"] = n
    return out


def avaliar_agua(prever, particao: str = "val", progresso: bool = True) -> dict:
    """Como `avaliar`, mas no Sen1Floods11: `prever(img)` recebe as 13 bandas e devolve
    um array booleano (512, 512), True = água. Os píxeis sem dados (−1) não contam."""
    from .dados import iterar_agua, recortes_agua

    n = len(recortes_agua(particao))
    tot = np.zeros(4, np.int64)
    itens = iterar_agua(particao)
    if progresso:
        from tqdm.auto import tqdm

        itens = tqdm(itens, total=n, desc=f"a avaliar ({particao})", leave=False)
    for _, img, m in itens:
        v = m >= 0
        tot += contagens(np.asarray(prever(img))[v], (m == 1)[v])
    out = resumo(*map(int, tot))
    out["recortes"] = n
    return out


def campos(previsao: np.ndarray, referencia: np.ndarray, area_min: int = 16) -> tuple[int, int, int]:
    """Campos encontrados num recorte (Dia 3). `previsao` e `referencia` têm as 3 classes (0 fundo, 1 campo, 2 fronteira).

    Cada campo é uma componente conexa da classe 1 (píxeis de campo que se tocam; as fronteiras separam-nos).
    Um campo da referência conta como **encontrado** se alguma mancha prevista tiver IoU > 0,5 com ele
    (a regra do COCO para objetos). Só contam manchas e campos com pelo menos `area_min` píxeis.
    Devolve (campos na referência, manchas previstas, campos encontrados)."""
    from scipy import ndimage

    lr, nr = ndimage.label(np.asarray(referencia) == 1)
    lp, np_ = ndimage.label(np.asarray(previsao) == 1)
    ar = np.bincount(lr.ravel(), minlength=nr + 1)
    ap = np.bincount(lp.ravel(), minlength=np_ + 1)
    okr = np.flatnonzero(ar >= area_min)
    okr = okr[okr > 0]
    okp = np.flatnonzero(ap >= area_min)
    okp = okp[okp > 0]
    inter = np.bincount((lr.astype(np.int64) * (np_ + 1) + lp).ravel(), minlength=(nr + 1) * (np_ + 1))
    inter = inter.reshape(nr + 1, np_ + 1)
    iou_ = inter / np.maximum(ar[:, None] + ap[None, :] - inter, 1)
    achados = (iou_[okr][:, okp] > 0.5).any(1).sum() if len(okp) else 0
    return len(okr), len(okp), int(achados)


class Placar:
    """Guarda os resultados de cada regra e desenha-os como nos slides (IoU e Dice de campo)."""

    def __init__(self, classe: str = "campo"):
        self.classe = classe
        self.linhas: dict[str, dict] = {}

    def juntar(self, nome: str, resultado: dict) -> None:
        self.linhas[nome] = resultado

    def tabela(self) -> pd.DataFrame:
        df = pd.DataFrame(self.linhas).T
        cols = [c for c in ["IoU", "Dice", "precisão", "sensibilidade", "exatidão", "recortes"] if c in df]
        df = df[cols].astype(float).round(3)
        if "recortes" in df:
            df["recortes"] = df["recortes"].astype(int)
        return df

    def mostrar(self, titulo: str = "validação"):
        import matplotlib.pyplot as plt

        nomes = list(self.linhas)
        iou_ = [self.linhas[k]["IoU"] for k in nomes]
        dice_ = [self.linhas[k]["Dice"] for k in nomes]
        y = np.arange(len(nomes))[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(nomes) + 1))
        ax.barh(y + 0.18, iou_, 0.36, color="#56A998", label=f"IoU de {self.classe}")
        ax.barh(y - 0.18, dice_, 0.36, color="#3289CD", label=f"Dice de {self.classe}")
        for yi, v, w in zip(y, iou_, dice_):
            ax.text(v + 0.01, yi + 0.18, f"{v:.2f}".replace(".", ","), va="center", fontsize=9)
            ax.text(w + 0.01, yi - 0.18, f"{w:.2f}".replace(".", ","), va="center", fontsize=9)
        ax.set_yticks(y, nomes)
        ax.set_xlim(0, 1.05)
        ax.set_title(titulo)
        ax.legend(loc="lower right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        plt.tight_layout()
        plt.show()
