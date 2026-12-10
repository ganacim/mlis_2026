"""Leitura dos recortes do Fields of The World (FTW).

Cada recorte tem 256 × 256 píxeis e três ficheiros:

- janela A (fim do verão) e janela B (primavera): 4 bandas do Sentinel-2,
  pela ordem B04 (vermelho), B03 (verde), B02 (azul), B08 (infravermelho próximo),
  guardadas como refletância × 10000 (inteiros);
- máscara: 0 fundo, 1 campo, 2 fronteira. "Campo" é tudo o que é ≥ 1.

E do EuroSAT (Dia 3): 27 000 imagens Sentinel-2 RGB de 64 × 64 píxeis, cada uma com uma de 10 classes de uso do solo.

E do Sen1Floods11 (água, para o extra do Dia 1): recortes de 512 × 512 píxeis com as 13 bandas
do Sentinel-2 (B01 … B12, ver BANDAS_13) e uma máscara com 1 água, 0 não água, −1 sem dados (nuvens).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
LISTA = RAIZ / "dados" / "recortes.csv"
FTW = Path(os.environ.get("MLSI_FTW", RAIZ / "dados" / "ftw"))
LISTA_AGUA = RAIZ / "dados" / "sen1floods11.csv"
AGUA = Path(os.environ.get("MLSI_SEN1FLOODS11", RAIZ / "dados" / "sen1floods11"))
EUROSAT = Path(os.environ.get("MLSI_EUROSAT", RAIZ / "dados" / "eurosat"))

BANDAS = ["B04 (vermelho)", "B03 (verde)", "B02 (azul)", "B08 (infravermelho próximo)"]

BANDAS_13 = ["B01", "B02 (azul)", "B03 (verde)", "B04 (vermelho)", "B05", "B06", "B07",
             "B08 (infravermelho próximo)", "B8A", "B09", "B10", "B11 (infravermelho de onda curta)", "B12"]

# O recorte de Espanha que acompanha a aula do Dia 1 (do conjunto de teste).
RECORTE_DA_AULA = ("spain", "g4_00011_11")


def ficheiros(pais: str, aoi: str) -> dict[str, Path]:
    d = FTW / pais
    return {
        "a": d / "s2_images" / "window_a" / f"{aoi}.tif",
        "b": d / "s2_images" / "window_b" / f"{aoi}.tif",
        "mascara": d / "label_masks" / "semantic_3class" / f"{aoi}.tif",
    }


def _ler_tif(p: Path) -> np.ndarray:
    import rasterio

    if not p.exists():
        extra = " --agua" if "sen1floods11" in str(p) else ""
        raise FileNotFoundError(f"{p} não existe. Já correste `python baixar_dados.py{extra}`?")
    with rasterio.open(p) as r:
        return r.read()


def ler_recorte(pais: str, aoi: str, bruto: bool = False):
    """Devolve (a, b, mascara).

    a, b: arrays (4, 256, 256), em float32 (ou uint16, como no ficheiro, se bruto=True).
    mascara: array (256, 256) com 0 fundo, 1 campo, 2 fronteira.
    """
    f = ficheiros(pais, aoi)
    a, b = _ler_tif(f["a"]), _ler_tif(f["b"])
    if not bruto:
        a, b = a.astype(np.float32), b.astype(np.float32)
    return a, b, _ler_tif(f["mascara"])[0]


def recortes(particao: str | None = None) -> pd.DataFrame:
    """Lista dos recortes do curso (pais, aoi_id, particao): train, val ou test."""
    df = pd.read_csv(LISTA, dtype=str)
    if particao is not None:
        df = df[df.particao == particao].reset_index(drop=True)
    return df


def iterar(particao: str = "val"):
    """Percorre uma partição: devolve (pais, aoi, a, b, mascara) para cada recorte."""
    for r in recortes(particao).itertuples():
        a, b, m = ler_recorte(r.pais, r.aoi_id)
        yield r.pais, r.aoi_id, a, b, m


# Sen1Floods11 (água)

# O recorte do Paraguai do slide da exatidão (do conjunto de teste): só 4 % de água.
RECORTE_AGUA_DA_AULA = "Paraguay_511199"


def recortes_agua(particao: str | None = None) -> pd.DataFrame:
    """Lista dos recortes do Sen1Floods11 rotulados à mão (id, particao): train, val ou test."""
    df = pd.read_csv(LISTA_AGUA, dtype=str)
    if particao is not None:
        df = df[df.particao == particao].reset_index(drop=True)
    return df


def ficheiros_agua(id_: str) -> dict[str, Path]:
    return {"img": AGUA / "S2Hand" / f"{id_}_S2Hand.tif", "mascara": AGUA / "LabelHand" / f"{id_}_LabelHand.tif"}


def ler_agua(id_: str):
    """Devolve (img, mascara): img (13, 512, 512) em float32; mascara (512, 512) com 1 água, 0 não água, −1 sem dados."""
    f = ficheiros_agua(id_)
    return _ler_tif(f["img"]).astype(np.float32), _ler_tif(f["mascara"])[0]


def iterar_agua(particao: str = "val"):
    """Percorre uma partição do Sen1Floods11: devolve (id, img, mascara)."""
    for id_ in recortes_agua(particao).id:
        img, m = ler_agua(id_)
        yield id_, img, m


# EuroSAT (classificação, Dia 3)

CLASSES_EUROSAT = ["cultura anual", "floresta", "vegetação herbácea", "rodovia", "industrial", "pastagem",
                   "cultura permanente", "residencial", "rio", "mar/lago"]  # pela ordem das pastas (alfabética, em inglês)


def ler_eurosat():
    """Devolve (x, y): x (27000, 3, 64, 64) em uint8 (RGB), y (27000,) com a classe (0 a 9, ver CLASSES_EUROSAT).

    Lê as imagens de dados/eurosat/2750/<classe>/*.jpg (baixadas com `python baixar_dados.py --eurosat`) e guarda
    uma cópia em dados/eurosat/eurosat.npz, para as próximas vezes serem rápidas."""
    cache = EUROSAT / "eurosat.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    pasta = EUROSAT / "2750"
    if not pasta.exists():
        raise FileNotFoundError(f"{pasta} não existe. Já correste `python baixar_dados.py --eurosat`?")
    from PIL import Image

    xs, ys = [], []
    for k, c in enumerate(sorted(q.name for q in pasta.iterdir() if q.is_dir())):
        for f in sorted((pasta / c).glob("*.jpg")):
            xs.append(np.asarray(Image.open(f).convert("RGB")))
            ys.append(k)
    x, y = np.stack(xs).transpose(0, 3, 1, 2).copy(), np.array(ys, np.int64)
    np.savez(cache, x=x, y=y)
    return x, y


def particoes_eurosat(n: int = 27000, semente: int = 0):
    """Partição fixa (a dos slides): 80 % treino, 10 % validação, 10 % teste, ao acaso com a semente 0.
    Devolve três arrays de índices."""
    idx = np.random.default_rng(semente).permutation(n)
    a, b = int(0.8 * n), int(0.9 * n)
    return idx[:a], idx[a:b], idx[b:]
