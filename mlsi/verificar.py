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


# ---------------------------------------------------------------- Dia 2 (precisam do PyTorch)

def minimos_quadrados(f) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = X @ np.array([0.5, -1.0, 2.0]) + 0.3 + rng.normal(scale=0.1, size=500)
    theta = np.asarray(f(X, y), dtype=float).ravel()
    assert theta.shape == (4,), (f"com 3 entradas, theta deve ter 4 números (3 pesos e, no fim, o b), não {theta.shape}. "
                                 "Juntou a coluna de uns a X?")
    ref = np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), y, rcond=None)[0]
    assert np.allclose(theta, ref, atol=1e-6), f"esperava {np.round(ref, 4)}, deu {np.round(theta, 4)}. É (XᵀX) θ = Xᵀy"
    _ok(f"mínimos quadrados corretos (neste exemplo, pesos {np.round(ref[:3], 2)} e b = {ref[3]:.2f})")


def sigmoide(f) -> None:
    import torch

    z = torch.tensor([0.0, 2.0, -2.0, 30.0, -30.0])
    p = f(z)
    assert torch.is_tensor(p) and p.shape == z.shape, "a sigmoide deve devolver um tensor com a mesma forma de z"
    assert torch.allclose(p, torch.sigmoid(z), atol=1e-6), f"σ(0), σ(2), σ(−2) deviam ser 0,5, 0,881, 0,119; deu {p[:3].tolist()}"
    _ok("sigmoide correta: σ(0) = 0,5, σ(2) = 0,881, σ(−2) = 0,119")


def bce(f) -> None:
    import torch
    import torch.nn.functional as F

    p = torch.tensor([0.9, 0.9, 0.2, 0.5], dtype=torch.float64)
    y = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    L = f(p, y)
    assert torch.is_tensor(L) and L.ndim == 0, "a loss deve ser um número só (a média sobre os pixels)"
    ref = F.binary_cross_entropy(p, y)
    assert _perto(L, ref, 1e-6), f"esperava {float(ref):.4f}, deu {float(L):.4f}. É a média de −[y log p + (1 − y) log(1 − p)]"
    assert _perto(f(p[:1], y[:1]), -np.log(0.9), 1e-6), "acertou com confiança (p = 0,9, y = 1): a loss deve ser −log 0,9 = 0,105"
    _ok(f"entropia cruzada correta (neste exemplo, {float(ref):.4f})")


def gradiente(f) -> None:
    import torch

    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, generator=g, dtype=torch.float64)
    y = (torch.rand(50, generator=g, dtype=torch.float64) < 0.6).double()
    w = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    p = torch.sigmoid(w * x + b)
    L = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()
    L.backward()
    gw, gb = f(x, y, 0.7, -0.3)
    assert _perto(gw, w.grad, 1e-6), f"dL/dw: o autograd dá {float(w.grad):.5f}, a tua conta deu {float(gw):.5f}"
    assert _perto(gb, b.grad, 1e-6), f"dL/db: o autograd dá {float(b.grad):.5f}, a tua conta deu {float(gb):.5f}"
    _ok("gradiente à mão igual ao do autograd (backward)")


def convolucao(f) -> None:
    import torch

    img = torch.tensor([[2, 2, 2, 8, 8], [2, 2, 2, 8, 8], [2, 2, 8, 8, 8], [2, 2, 8, 8, 8], [2, 2, 8, 8, 8]], dtype=torch.float32)
    sobel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    s = f(img, sobel)
    assert torch.is_tensor(s) and s.shape == (3, 3), f"sem padding, uma imagem 5×5 e um filtro 3×3 dão uma saída 3×3, não {tuple(s.shape)}"
    esperado = torch.tensor([[6, 24, 18], [18, 24, 6], [24, 24, 0]], dtype=torch.float32)
    assert s[0, 0] == 6, f"a primeira janela (linhas 1 a 3, colunas 1 a 3) deve dar 6, deu {float(s[0, 0])}"
    assert torch.allclose(s, esperado), f"esperava\n{esperado}\ndeu\n{s}"
    _ok("convolução correta: [[6, 24, 18], [18, 24, 6], [24, 24, 0]]")


def cnn(f) -> None:
    import torch
    import torch.nn as nn

    from .treino import n_parametros

    for L, n in [(1, 2433), (4, 30369), (8, 67617)]:
        m = f(8, L)
        assert isinstance(m, nn.Module), "cnn deve devolver um nn.Module (por exemplo, um nn.Sequential)"
        k = n_parametros(m)
        assert k == n, (f"com {L} camadas esperava {n} parâmetros (os da aula), deu {k}. Cada camada: Conv2d 3×3 "
                        f"com padding=1, BatchNorm2d e ReLU; no fim uma Conv2d 1×1 com 1 saída")
    z = f(8, 2).eval()(torch.zeros(2, 8, 32, 32))
    assert z.shape == (2, 1, 32, 32), f"a saída deve ter forma (N, 1, H, W) igual à entrada, deu {tuple(z.shape)}"
    _ok("CNN correta: 2 433, 30 369 e 67 617 parâmetros com 1, 4 e 8 camadas (como na aula)")


def campo_receptivo(f) -> None:
    import torch.nn as nn

    for camadas, esperado in [([nn.Conv2d(1, 1, 3, padding=1)], 3),
                              ([nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Conv2d(2, 1, 3, padding=1)], 5),
                              ([nn.Conv2d(1, 1, 5, padding=2), nn.Conv2d(1, 1, 3, padding=1), nn.Conv2d(1, 1, 3, padding=1)], 9)]:
        m = nn.Sequential(*camadas)
        for c in m:
            if isinstance(c, nn.Conv2d):
                nn.init.constant_(c.weight, 0.1)
                nn.init.constant_(c.bias, 1.0)
        r = f(m, canais=1, tamanho=31)
        assert r == esperado, f"numa rede com campo receptivo {esperado} pixels, a tua função deu {r}"
    _ok("campo receptivo medido corretamente (3, 5 e 9 pixels nos exemplos)")


def aumento(f) -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 10000, (8, 6, 6)).astype(np.uint16)
    y = (x[0] > 5000).astype(np.uint8)
    vistas = set()
    for _ in range(200):
        xa, ya = f(x, y)
        xa, ya = np.asarray(xa), np.asarray(ya)
        assert xa.shape == x.shape and ya.shape == y.shape, "a forma da imagem e da máscara não pode mudar"
        assert np.array_equal(ya, (xa[0] > 5000)), "a máscara precisa girar/espelhar exatamente como a imagem"
        vistas.add(xa.tobytes())
    assert len(vistas) == 8, f"devia sair cada uma das 8 versões (4 rotações × espelho ou não); saíram {len(vistas)}"
    _ok("aumento de dados correto: as 8 versões aparecem e a máscara acompanha a imagem")


# ---------------------------------------------------------------- Dia 3

def softmax(f) -> None:
    import torch

    z = torch.tensor([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0], [1000.0, 0.0, -1000.0]])
    p = f(z)
    assert torch.is_tensor(p) and p.shape == z.shape, "a softmax deve devolver um tensor com a mesma forma de z"
    assert torch.isfinite(p).all(), ("com logits grandes (1000) a softmax não pode dar nan nem inf: subtraia o maior logit "
                                    "de cada linha antes da exponencial (não muda o resultado)")
    assert torch.allclose(p.sum(1), torch.ones(3), atol=1e-6), "cada linha deve somar 1"
    assert torch.allclose(p, torch.softmax(z, 1), atol=1e-6), f"esperava {torch.softmax(z, 1)[0].tolist()} na 1.ª linha"
    _ok("softmax correta: [2; 1; 0,1] → [0,659; 0,242; 0,099], e estável com logits grandes")


def entropia_cruzada(f) -> None:
    import torch
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(0)
    z = torch.randn(64, 10, generator=g) * 3
    y = torch.randint(10, (64,), generator=g)
    L = f(z, y)
    assert torch.is_tensor(L) and L.ndim == 0, "a loss deve ser um número só (a média sobre as imagens)"
    ref = F.cross_entropy(z, y)
    assert _perto(L, ref, 1e-5), f"esperava {float(ref):.4f}, deu {float(L):.4f}. É a média de −log p[y] (p = softmax(z))"
    zz = torch.tensor([[200.0, 0.0, -200.0]])
    assert torch.isfinite(f(zz, torch.tensor([2]))), "com logits grandes não pode dar inf: use torch.logsumexp"
    _ok(f"entropia cruzada correta (neste exemplo, {float(ref):.4f}, igual a F.cross_entropy)")


def classificador(f) -> None:
    import torch

    from .treino import n_parametros

    m = f()
    n = n_parametros(m)
    assert n == 1176746, f"a CNN da aula tem 1 176 746 parâmetros, a sua tem {n}"
    z = m.eval()(torch.zeros(2, 3, 64, 64))
    assert z.shape == (2, 10), f"a saída deve ter forma (N, 10): 10 logits por imagem, não {tuple(z.shape)}"
    z = m.eval()(torch.zeros(1, 3, 128, 128))
    assert z.shape == (1, 10), "com a média global, a rede deve aceitar imagens de qualquer tamanho"
    _ok("classificador correto: 1 176 746 parâmetros, 10 logits por imagem, aceita qualquer tamanho")


def matriz_confusao(f) -> None:
    ref = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    prev = np.array([0, 1, 1, 1, 2, 2, 2, 0, 2])
    C = np.asarray(f(prev, ref, 3))
    esperado = np.array([[1, 1, 0], [0, 2, 1], [1, 0, 3]])
    assert C.shape == (3, 3), f"com 3 classes a matriz é 3 × 3, não {C.shape}"
    assert np.array_equal(C, esperado), (f"esperava\n{esperado}\n(linha = classe verdadeira, coluna = classe prevista), "
                                         f"deu\n{C}")
    _ok("matriz de confusão correta (linha = classe verdadeira, coluna = prevista)")


def gradcam(f) -> None:
    import torch
    import torch.nn as nn

    # Numa rede "mapas → média global → linear", o Grad-CAM tem fórmula: o gradiente da nota da classe c em
    # relação ao mapa k é w[c, k] / (H·W) em todos os píxeis, logo α_k = w[c, k] / (H·W).
    torch.manual_seed(0)
    mapas = nn.Conv2d(3, 6, 3, padding=1)
    lin = nn.Linear(6, 4)
    modelo = nn.Sequential(mapas, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), lin).eval()
    x = torch.randn(1, 3, 7, 7)
    with torch.no_grad():
        A = torch.relu(mapas(x))[0]
    for c in (1, 3):
        with torch.no_grad():
            esperado = torch.relu((lin.weight[c].view(6, 1, 1) / 49 * A).sum(0))
        cam = f(modelo, modelo[1], x, c)
        cam = torch.as_tensor(cam).detach().squeeze()
        assert cam.shape == (7, 7), f"o mapa deve ter a forma dos mapas da camada (7 × 7), não {tuple(cam.shape)}"
        assert torch.allclose(cam, esperado, atol=1e-5), ("o mapa não confere. Passos: (1) hook na camada para guardar "
                                                          "os mapas A; (2) g = autograd.grad(z[0, classe], A); "
                                                          "(3) α = média de g em cada mapa; (4) ReLU(Σ α_k A_k)")
    _ok("Grad-CAM correto")


def conv_transposta(f) -> None:
    import torch
    import torch.nn.functional as F

    casos = [(torch.tensor([[1.0, 2], [3, 4]]), torch.tensor([[1.0, 0], [1, 1]]), 2),
             (torch.tensor([[1.0, 2], [3, 4]]), torch.ones(3, 3), 2),
             (torch.randn(3, 4, generator=torch.Generator().manual_seed(0)),
              torch.randn(3, 3, generator=torch.Generator().manual_seed(1)), 2)]
    for x, w, s in casos:
        ref = F.conv_transpose2d(x[None, None], w[None, None], stride=s)[0, 0]
        out = torch.as_tensor(f(x, w, s)).float()
        assert out.shape == ref.shape, (f"entrada {tuple(x.shape)}, filtro {tuple(w.shape)}, passo {s}: a saída tem forma "
                                        f"{tuple(ref.shape)} = (n − 1)·passo + k, não {tuple(out.shape)}")
        assert torch.allclose(out, ref, atol=1e-5), f"esperava\n{ref}\ndeu\n{out}"
    _ok("convolução transposta correta: igual a F.conv_transpose2d nos três casos (2×2, 3×3 com sobreposição, ao acaso)")


def unet(f) -> None:
    import torch

    from .treino import n_parametros

    m = f(8, 3)
    n = n_parametros(m)
    assert n == 1951203, f"a U-Net pequena da aula tem 1 951 203 parâmetros, a sua tem {n}"
    for t in (64, 256):
        z = m.eval()(torch.zeros(1, 8, t, t))
        assert z.shape == (1, 3, t, t), f"entrada (1, 8, {t}, {t}): a saída deve ter forma (1, 3, {t}, {t}), não {tuple(z.shape)}"
    _ok("U-Net correta: 1 951 203 parâmetros, 3 números por píxel, saída do tamanho da entrada")


def dice_suave(f) -> None:
    import torch

    z = torch.tensor([[[[2.0, -1.0], [0.5, 0.0]], [[0.0, 1.0], [0.5, 2.0]], [[-1.0, 0.0], [1.0, -2.0]]]])
    y = torch.tensor([[[0, 1], [2, 1]]])
    L = f(z, y)
    assert torch.is_tensor(L) and L.ndim == 0, "a perda Dice deve ser um número só"
    assert _perto(L, 0.32584, 1e-4), (f"esperava 0,3258 (Dice por classe 0,726, 0,782, 0,515), deu {float(L):.4f}. "
                                      "É 1 − a média, nas 3 classes, de 2 Σ p·r / (Σ p + Σ r), com p = softmax(z)")
    z.requires_grad_(True)
    f(z, y).backward()
    assert z.grad is not None and z.grad.abs().sum() > 0, "a perda tem de ser derivável (use a softmax, não o argmax)"
    _ok("perda Dice correta (neste exemplo, 0,3258) e derivável")


# ---------------------------------------------------------------- Dia 4

def atencao(f) -> None:
    import torch
    import torch.nn.functional as F

    X = torch.tensor([[2.0, 0.0], [2.0, 1.0], [0.0, 2.0]])  # o exemplo à mão do slide (2 pixels de campo, 1 de estrada)
    Y = f(X, X, X)
    assert torch.is_tensor(Y) and Y.shape == (3, 2), f"com 3 tokens de 2 números, a saída tem forma (3, 2), não {tuple(Y.shape)}"
    esperado = torch.tensor([[1.94, 0.54], [1.85, 0.77], [0.46, 1.72]])
    assert torch.allclose(Y, esperado, atol=0.01), (f"no exemplo do slide esperava ≈ {esperado.tolist()}, deu "
                                                    f"{Y.round(decimals=2).tolist()}. Lembre do √d e da softmax em cada linha")
    g = torch.Generator().manual_seed(0)
    Q, K, V = (torch.randn(7, 16, generator=g) for _ in range(3))
    assert torch.allclose(f(Q, K, V), F.scaled_dot_product_attention(Q, K, V), atol=1e-5), \
        "com 7 tokens de 16 números ao acaso, não confere com F.scaled_dot_product_attention"
    _ok("atenção correta: o exemplo do slide (1,94; 0,54 …) e igual a F.scaled_dot_product_attention")


def patches(f) -> None:
    import torch

    x = torch.arange(3 * 64 * 48, dtype=torch.float32).reshape(3, 64, 48)
    t = f(x, 16)
    assert torch.is_tensor(t) and t.shape == (12, 768), (f"uma imagem 3 × 64 × 48 em patches de 16 dá 4 × 3 = 12 tokens "
                                                         f"de 3·16·16 = 768 números, não {tuple(t.shape)}")
    for k, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (3, 2)]):
        i = r * 3 + c
        ref = x[:, 16 * r:16 * r + 16, 16 * c:16 * c + 16].reshape(-1)
        assert torch.equal(t[i], ref), (f"o token {i} devia ser o patch da linha {r}, coluna {c} (lido linha a linha), "
                                        "achatado na ordem (canal, linha, coluna)")
    _ok("patches corretos: uma linha por patch, lidos da esquerda para a direita e de cima para baixo")


def ponto_interior(f) -> None:
    from scipy import ndimage

    m = np.zeros((20, 30), bool)
    m[4:15, 3:28] = True    # um retângulo
    m[14:20, 3:6] = True    # com uma perna que toca a borda da imagem
    x, y = f(m)
    assert m[int(y), int(x)], f"o ponto ({x}, {y}) está fora da máscara. Lembre: (x, y) = (coluna, linha)"
    d = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    assert d[int(y), int(x)] == d.max(), "o ponto devia ser o mais longe da borda (o máximo da transformada de distância)"
    m2 = np.zeros((10, 10), bool)
    m2[:, 6:] = True        # encostada na borda da imagem: a borda da imagem também conta como borda
    x2, y2 = f(m2)
    assert int(x2) in (7, 8), (f"numa faixa de 4 colunas encostada na borda direita, o ponto mais interior fica no meio "
                               f"(coluna 7 ou 8), não na coluna {int(x2)}: use np.pad antes da transformada de distância")
    _ok("ponto interior correto: dentro da máscara e o mais longe da borda")


def rotulo_3classes(f) -> None:
    a = np.zeros((8, 10), bool)
    a[1:6, 1:5] = True
    b = np.zeros((8, 10), bool)
    b[1:6, 5:9] = True     # encostado em a
    y = np.asarray(f([a, b], (8, 10)))
    assert y.shape == (8, 10), f"a máscara deve ter a forma pedida (8, 10), não {y.shape}"
    assert set(np.unique(y)) <= {0, 1, 2}, "só pode haver as classes 0, 1 e 2"
    assert (y[~(a | b)] == 0).all(), "fora das máscaras é fundo (0)"
    assert y[3, 2] == 1 and y[3, 6] == 1, "o interior de cada máscara é campo (1)"
    assert y[1, 1] == 2 and y[3, 4] == 2 and y[3, 5] == 2, "a borda de cada máscara é fronteira (2), também onde as duas se tocam"
    assert (y == 2).sum() == 28, f"cada retângulo 5 × 4 tem 14 píxeis de borda (28 no total); deu {(y == 2).sum()}"
    _ok("máscara de 3 classes correta: interior = campo, borda de 1 píxel = fronteira, o resto = fundo")


def perda_sam(f) -> None:
    import torch
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 3, 16, 16, generator=g) * 3
    alvo = (torch.rand(5, 16, 16, generator=g) > 0.6).float()
    iou_prev = torch.rand(5, 3, generator=g)
    a = alvo[:, None].expand_as(logits)
    bce = F.binary_cross_entropy_with_logits(logits, a, reduction="none").mean((2, 3))
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * a).sum((2, 3)) + 1) / (p.sum((2, 3)) + a.sum((2, 3)) + 1)
    tot = bce + dice
    j = tot.argmin(1)
    b = logits > 0
    iou_real = (b & (a > 0.5)).sum((2, 3)) / (b | (a > 0.5)).sum((2, 3)).clamp(min=1)
    ref = tot[torch.arange(5), j].mean() + F.mse_loss(iou_prev, iou_real)
    L = f(logits, alvo, iou_prev)
    assert torch.is_tensor(L) and L.ndim == 0, "a perda deve ser um número só"
    media = tot.mean() + F.mse_loss(iou_prev, iou_real)
    assert not _perto(L, media, 1e-5), "das 3 máscaras de cada objeto só conta a de menor perda (não a média das 3)"
    assert _perto(L, ref, 1e-4), (f"esperava {float(ref):.4f}, deu {float(L):.4f}. É a média, nos objetos, do mínimo "
                                  "(nas 3 máscaras) de BCE + Dice, mais o erro quadrático médio entre o IoU previsto e o real")
    _ok(f"perda do SAM correta (neste exemplo, {float(ref):.4f}): a melhor das 3 máscaras + o erro do IoU previsto")


def correcao(f) -> None:
    ref = np.zeros((40, 40), bool)
    ref[5:35, 5:35] = True
    falta = ref.copy()
    falta[5:35, 20:35] = False          # a máscara só pegou a metade esquerda do campo
    falta[2:5, 5:10] = True             # e invadiu um pouquinho
    (x, y), r = f(falta, ref)
    assert r == 1, "o maior erro é a metade do campo que faltou: o clique devia ser positivo (1)"
    assert ref[int(y), int(x)] and not falta[int(y), int(x)], f"o clique ({x}, {y}) devia cair na parte que faltou"
    assert 24 <= x <= 30, f"o clique devia ficar no meio da parte que faltou (coluna ~27), não na coluna {x}"
    invade = ref.copy()
    invade[5:35, 35:] = True            # a máscara invadiu uma faixa grande à direita
    (x, y), r = f(invade, ref)
    assert r == 0, "o maior erro é a faixa invadida: o clique devia ser negativo (0)"
    assert invade[int(y), int(x)] and not ref[int(y), int(x)], f"o clique ({x}, {y}) devia cair na parte invadida"
    _ok("correção correta: clique positivo no meio do que faltou, negativo no meio do que invadiu")
