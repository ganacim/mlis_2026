"""Visualização: cor verdadeira, falsa cor, máscaras e mapas de erros."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# As mesmas cores dos slides.
VERDE, AMARELO, LARANJA, MAGENTA, CINZA = "#56A998", "#E4AC16", "#DF6E20", "#CF3086", "#4a4a4a"
CMAP_NDVI = LinearSegmentedColormap.from_list("ndvi", ["#784828", "#d6be6e", "#96c85a", "#146e28"])
CMAP_MASCARA = ListedColormap([CINZA, VERDE, AMARELO])


def realce(x: np.ndarray, lo=None, hi=None) -> np.ndarray:
    """Estica os valores para [0, 1], cortando os 2 % mais escuros e os 2 % mais claros."""
    if lo is None:
        lo, hi = np.percentile(x, [2, 98])
    return np.clip((x - lo) / (hi - lo), 0, 1)


def rgb(img: np.ndarray, bandas=(0, 1, 2), por_banda: bool = False) -> np.ndarray:
    """Cor verdadeira: bandas B04, B03, B02 → (H, W, 3) pronto para imshow.

    No Sen1Floods11 (13 bandas) usa bandas=(3, 2, 1), por_banda=True: as imagens têm bruma
    (topo da atmosfera) e ficam azuladas se as três bandas forem esticadas juntas."""
    if por_banda:
        return np.stack([realce(img[k]) for k in bandas], -1)
    return np.moveaxis(realce(img[list(bandas)]), 0, -1)


def falsa_cor(img: np.ndarray) -> np.ndarray:
    """Falsa cor: infravermelho, vermelho, verde → vermelho, verde, azul. A vegetação fica vermelha."""
    return np.moveaxis(realce(img[[3, 0, 1]]), 0, -1)


def mostrar(*imagens, titulos=None, cmap=None, tamanho=3.6, barra=False):
    """Mostra várias imagens lado a lado. Cada imagem pode ser (H, W) ou (H, W, 3)."""
    n = len(imagens)
    fig, axs = plt.subplots(1, n, figsize=(tamanho * n, tamanho), squeeze=False)
    for i, (ax, im) in enumerate(zip(axs[0], imagens)):
        h = ax.imshow(im, cmap=cmap if np.ndim(im) == 2 else None, interpolation="nearest")
        if barra and np.ndim(im) == 2:
            fig.colorbar(h, ax=ax, fraction=0.046)
        if titulos:
            ax.set_title(titulos[i])
        ax.set_axis_off()
    plt.tight_layout()
    plt.show()


def mostrar_mascara(m: np.ndarray, ax=None, titulo="máscara"):
    """Máscara de 3 classes: fundo cinzento, campo verde, fronteira amarela."""
    sozinho = ax is None
    if sozinho:
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.imshow(m, cmap=CMAP_MASCARA, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(titulo)
    ax.set_axis_off()
    if sozinho:
        plt.show()


def mapa_erros(previsao: np.ndarray, referencia: np.ndarray) -> np.ndarray:
    """Imagem RGB, como nos slides: acertos de campo a verde, fundo certo a branco,
    falsos positivos (disse campo, não era) a laranja, falsos negativos (era campo, falhou) a magenta."""
    p, r = previsao.astype(bool), referencia.astype(bool)
    cores = {VERDE: p & r, LARANJA: p & ~r, MAGENTA: ~p & r}
    out = np.ones(p.shape + (3,))
    for cor, onde in cores.items():
        out[onde] = [int(cor[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return out


def legenda_erros():
    return "verde: campo certo · branco: fundo certo · laranja: falso positivo · magenta: falso negativo"
