"""Testes rápidos para as funções que escreves nos notebooks.

Cada função imprime ✓ quando está tudo bem, ou levanta um AssertionError
com uma pista sobre o que está errado.
"""

import numpy as np


def _ok(msg: str) -> None:
    print(f"✓ {msg}")


def _perto(x, y, tol=1e-6) -> bool:
    return abs(float(x) - float(y)) <= tol


def ndvi(f) -> None:
    img = np.zeros((4, 2, 2), np.float32)
    img[0] = [[1000, 500], [3000, 0]]  # vermelho
    img[3] = [[3000, 500], [1000, 0]]  # infravermelho
    v = np.asarray(f(img))
    assert v.shape == (2, 2), f"o NDVI deve ter forma (2, 2) para uma imagem (4, 2, 2), não {v.shape}"
    assert _perto(v[0, 0], 0.5), f"NDVI com vermelho 1000 e infravermelho 3000 deve ser 0,5, deu {v[0, 0]}"
    assert _perto(v[0, 1], 0.0), "com vermelho = infravermelho o NDVI deve ser 0"
    assert _perto(v[1, 0], -0.5), "com vermelho 3000 e infravermelho 1000 o NDVI deve ser −0,5"
    assert np.isfinite(v[1, 1]), "num píxel com tudo a zero o NDVI não pode dar nan: evita dividir por zero"
    _ok("NDVI correto")


def variancia_entre(f) -> None:
    x = np.array([1, 2, 2, 3, 7, 8, 8, 9], float)
    for t, esperado in [(1.5, 16 / 7), (5.0, 9.0), (7.5, 20 / 3)]:
        v = f(x, t)
        assert _perto(v, esperado, 1e-3), f"com t = {t} devia dar {esperado:.2f} (exemplo dos slides), deu {v:.3f}"
    assert _perto(f(x, 100.0), 0.0), "se uma das classes fica vazia, a variância entre classes é 0"
    _ok("variância entre classes certa no exemplo dos slides (2,29 · 9,00 · 6,67)")


def otsu(f) -> None:
    from skimage.filters import threshold_otsu

    x = np.array([1, 2, 2, 3, 7, 8, 8, 9], float)
    t = f(x)
    assert 3 <= t < 7, f"no exemplo dos slides o limiar deve separar {{1,2,2,3}} de {{7,8,8,9}}, deu t = {t}"
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.normal(0.2, 0.05, 3000), rng.normal(0.7, 0.1, 5000)])
    t, ts = f(y), threshold_otsu(y)
    largura = (y.max() - y.min()) / 256
    assert abs(t - ts) <= 2 * largura, f"num exemplo aleatório deu {t:.3f}; o scikit-image dá {ts:.3f}"
    _ok("Otsu certo no exemplo dos slides e igual ao do scikit-image")


def metricas() -> None:
    from . import metricas as m

    p = np.array([[1, 1, 0], [1, 0, 0]], bool)
    r = np.array([[1, 0, 0], [1, 1, 1]], bool)
    c = m.contagens(p, r)
    assert tuple(c) == (2, 1, 2, 1), f"contagens: esperava (vp, fp, fn, vn) = (2, 1, 2, 1), deu {tuple(c)}"
    vp, fp, fn, _ = c
    for nome, f, esperado in [("precisão", m.precisao, 2 / 3), ("sensibilidade", m.sensibilidade, 2 / 4),
                              ("IoU", m.iou, 2 / 5), ("Dice", m.dice, 4 / 7)]:
        v = f(vp, fp, fn)
        assert v is not None and _perto(v, esperado), f"{nome}: esperava {esperado:.3f}, deu {v}"
    for nome, f in [("precisão", m.precisao), ("sensibilidade", m.sensibilidade), ("IoU", m.iou), ("Dice", m.dice)]:
        assert np.isfinite(f(0, 0, 0)), f"{nome}(0, 0, 0) não pode dar erro nem nan: evita dividir por zero"
    i = m.iou(vp, fp, fn)
    assert _perto(m.dice(vp, fp, fn), 2 * i / (1 + i)), "Dice = 2 IoU / (1 + IoU) devia verificar-se"
    _ok("contagens, precisão, sensibilidade, IoU e Dice corretos")


def pca(f) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3)) @ np.array([[3, 0, 0], [1, 1, 0], [0, 0, 0.2]]) + 5
    media, lam, V = f(X)
    assert np.allclose(media, X.mean(0)), "a média deve ser a média de cada coluna"
    assert np.all(np.diff(lam) <= 1e-12), "os valores próprios devem vir por ordem decrescente"
    ref = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2 / (len(X) - 1)
    assert np.allclose(lam, ref), f"valores próprios {np.round(lam, 3)}, esperava {np.round(ref, 3)}"
    assert np.allclose(V.T @ V, np.eye(3), atol=1e-8), "as colunas de V devem ser ortonormadas"
    C = np.cov(X, rowvar=False)
    assert np.allclose(C @ V[:, 0], lam[0] * V[:, 0]), "a 1.ª coluna de V deve ser o vetor próprio do maior valor próprio"
    _ok("PCA correto")


def kmeans(f) -> None:
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(c, 0.3, (200, 2)) for c in ([0, 0], [3, 0], [0, 3])])
    c0 = np.array([[1.5, 1.5], [1.6, 1.4], [1.4, 1.6]])
    rotulos, centros, custos = f(X, c0)
    custos = np.asarray(custos, float)
    assert len(custos) >= 2, "devolve a lista com o custo J de cada iteração"
    assert np.all(np.diff(custos) <= 1e-9), f"o custo J nunca pode subir, mas subiu: {np.round(custos, 2)}"
    J = ((X - centros[rotulos]) ** 2).sum()
    assert _perto(J, custos[-1], 1e-6 * J), "o último custo deve ser a soma das distâncias ao quadrado aos centros finais"
    assert len(np.unique(rotulos)) == 3, "com estes três grupos bem separados, cada um deve ficar com o seu centro"
    _ok(f"k-means correto: J desceu de {custos[0]:.1f} para {custos[-1]:.1f} em {len(custos)} iterações")


def ndwi(f) -> None:
    img = np.zeros((13, 2, 2), np.float32)
    img[2] = [[3000, 500], [1000, 0]]  # B03, verde
    img[7] = [[1000, 500], [3000, 0]]  # B08, infravermelho próximo
    v = np.asarray(f(img))
    assert v.shape == (2, 2), f"o NDWI deve ter forma (2, 2) para uma imagem (13, 2, 2), não {v.shape}"
    assert _perto(v[1, 0], -0.5), "usa o B08 (índice 7) e o B03 (índice 2): com verde 1000 e infravermelho 3000 dá −0,5"
    assert _perto(v[0, 0], 0.5), f"NDWI com verde 3000 e infravermelho 1000 deve ser 0,5, deu {v[0, 0]}"
    assert _perto(v[0, 1], 0.0), "com verde = infravermelho o NDWI deve ser 0"
    assert np.isfinite(v[1, 1]), "num píxel com tudo a zero o NDWI não pode dar nan: evita dividir por zero"
    _ok("NDWI correto")
