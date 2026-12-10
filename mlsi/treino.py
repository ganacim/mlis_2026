"""Treinar redes no FTW com PyTorch (Dia 2 em diante); no fim, o que o Dia 3 acrescenta (EuroSAT e 3 classes).

Cada pixel tem 8 números: as 4 bandas da janela A seguidas das 4 da janela B
(B04, B03, B02, B08, B04, B03, B02, B08). O alvo é "campo" = máscara >= 1, como no Dia 1.
Todos os modelos devolvem um número (logit) por pixel, com forma (N, 1, H, W):
campo se o logit for > 0, ou seja, se a probabilidade sigmoide(logit) for > 0,5.

Uso típico:

    from mlsi import treino
    dev = treino.dispositivo()
    xt, yt = treino.carregar("train")
    xv, yv = treino.carregar("val")
    hist = treino.treinar(modelo, (xt, yt), (xv, yv), epocas=10)
    treino.curvas(hist)
    treino.avaliar(modelo, (xv, yv))          # IoU e Dice de campo agregados, como mlsi.avaliar
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from . import metricas
from .dados import recortes, ler_recorte

# Média e desvio de cada uma das 8 bandas (refletância × 10000) nos 1958 recortes de treino.
# Calculados uma vez com `estatisticas(*carregar("train"))`; ficam fixos para todos usarem a mesma normalização.
MEDIA = np.array([1465.39, 1167.34, 808.25, 2973.29, 1126.02, 995.24, 649.60, 3025.80], np.float32)
DESVIO = np.array([782.72, 507.51, 404.13, 732.26, 677.14, 465.03, 361.47, 874.06], np.float32)

# Média e desvio do NDVI da janela A nos recortes de treino (para o neurônio de uma entrada).
MEDIA_NDVI, DESVIO_NDVI = 0.3673, 0.2304


def dispositivo() -> torch.device:
    """A GPU, se houver: NVIDIA (cuda), depois Apple (mps); senão o processador (cpu)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- dados

def escolher(particao: str, n: int, semente: int = 123) -> list[int]:
    """Os índices de n recortes ao acaso da partição (sempre os mesmos para a mesma semente).
    Com a semente 123 são os 16 (e os 128) recortes da experiência do overfitting nos slides."""
    g = torch.Generator().manual_seed(semente)
    return torch.randperm(len(recortes(particao)), generator=g)[:n].tolist()


def carregar(particao: str = "train", n: int | None = None, semente: int = 123, progresso: bool = True,
             classes: int = 2):
    """Lê os recortes de uma partição para a memória.

    Devolve (x, y): x com forma (N, 8, 256, 256) em uint16 (como nos arquivos; ocupa metade de float32),
    y com forma (N, 256, 256) em uint8, 1 = campo (máscara >= 1).
    O treino inteiro (1958 recortes) ocupa cerca de 2 GB de memória.
    Com n, só n recortes ao acaso (ver `escolher`).
    Com classes=3 (Dia 3), y é a máscara inteira: 0 fundo, 1 campo, 2 fronteira.
    """
    df = recortes(particao)
    if n is not None:
        df = df.iloc[escolher(particao, n, semente)]
    itens = df.itertuples()
    if progresso:
        from tqdm.auto import tqdm

        itens = tqdm(itens, total=len(df), desc=f"a ler {particao}", leave=False)
    x = np.empty((len(df), 8, 256, 256), np.uint16)
    y = np.empty((len(df), 256, 256), np.uint8)
    for k, r in enumerate(itens):
        a, b, m = ler_recorte(r.pais, r.aoi_id, bruto=True)
        x[k, :4], x[k, 4:], y[k] = a, b, (m if classes == 3 else m >= 1)
    return x, y


def estatisticas(x: np.ndarray, y=None):
    """Média e desvio de cada banda em x (N, 8, H, W). Foi assim que se calcularam MEDIA e DESVIO."""
    xx = x.astype(np.float64)
    return xx.mean((0, 2, 3)), xx.std((0, 2, 3), ddof=1)


def normalizar(x, dev=None) -> torch.Tensor:
    """(x − média) / desvio, banda a banda, em float32. Aceita (8, H, W) ou (N, 8, H, W), em numpy ou torch.
    Com dev, leva primeiro x para esse dispositivo (em uint16, que é metade do tamanho) e normaliza lá."""
    if not torch.is_tensor(x):
        x = torch.from_numpy(np.ascontiguousarray(x))
    if dev is not None:
        dev = torch.device(dev)
        x = x.to(dev) if dev.type == "cuda" else x.float().to(dev)  # (a GPU da Apple não aceita uint16)
    forma = (8, 1, 1) if x.ndim == 3 else (1, 8, 1, 1)
    m = torch.as_tensor(MEDIA, device=x.device).view(forma)
    s = torch.as_tensor(DESVIO, device=x.device).view(forma)
    return (x.float() - m) / s


def aumentar(x: np.ndarray, y: np.ndarray):
    """Aumento de dados: uma das 8 versões do recorte (4 rotações de 90°, com ou sem espelho), igual na máscara.
    x (8, H, W), y (H, W), em numpy."""
    k = np.random.randint(4)
    x, y = np.rot90(x, k, (-2, -1)), np.rot90(y, k, (-2, -1))
    if np.random.rand() < 0.5:
        x, y = x[..., ::-1], y[..., ::-1]
    return x, y


class Recortes(Dataset):
    """Dataset do PyTorch com os recortes já lidos por `carregar`.

    Cada item é (x, y): x (8, H, W) em uint16, como no arquivo; y (H, W) em uint8, 1 = campo.
    A normalização faz-se depois, já no lote e na GPU: `normalizar(xb, dev)` (é muito mais rápido).
    aumento: False, True (usa `aumentar`) ou uma função (x, y) -> (x, y) em numpy.
    tamanho: se dado, cada item é um pedaço tamanho × tamanho do recorte, num lugar ao acaso
    (mais leve: útil para treinar sem GPU).
    """

    def __init__(self, x, y, aumento=False, tamanho: int | None = None):
        self.x, self.y = x, y
        self.aumento = aumentar if aumento is True else aumento
        self.tamanho = tamanho

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.tamanho:
            t = self.tamanho
            r, c = np.random.randint(0, x.shape[-2] - t + 1), np.random.randint(0, x.shape[-1] - t + 1)
            x, y = x[:, r:r + t, c:c + t], y[r:r + t, c:c + t]
        if self.aumento:
            x, y = self.aumento(x, y)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def lotes(x, y, lote: int = 16, aumento=False, tamanho=None, passos: int | None = None) -> DataLoader:
    """Um DataLoader que sorteia lotes de recortes (com reposição).
    Uma época tem `passos` lotes; por padrão, len(x) // lote (uma passada pelo treino, em média)."""
    ds = Recortes(x, y, aumento=aumento, tamanho=tamanho)
    passos = passos or max(1, len(ds) // lote)
    amostrador = RandomSampler(ds, replacement=True, num_samples=passos * min(lote, len(ds)))
    return DataLoader(ds, batch_size=min(lote, len(ds)), sampler=amostrador)


# ---------------------------------------------------------------- medir

def n_parametros(modelo) -> int:
    return sum(p.numel() for p in modelo.parameters())


@torch.no_grad()
def prever(modelo, x, lote: int = 16) -> torch.Tensor:
    """Logits (N, H, W) para recortes x (N, 8, H, W) em uint16, no processador."""
    modelo.eval()
    dev = next(modelo.parameters()).device
    saidas = [modelo(normalizar(x[i:i + lote], dev))[:, 0].float().cpu() for i in range(0, len(x), lote)]
    return torch.cat(saidas)


@torch.no_grad()
def avaliar(modelo, dados, lote: int = 16) -> dict:
    """IoU, Dice, precisão, sensibilidade e exatidão de campo, agregados sobre todos os recortes
    (as contagens são somadas e só depois se dividem, como em `mlsi.avaliar`). Também a loss média.
    `dados` = (x, y), como devolvido por `carregar`."""
    x, y = dados
    modelo.eval()
    dev = next(modelo.parameters()).device
    tot = torch.zeros(4, dtype=torch.float64, device=dev)
    perda = 0.0
    for i in range(0, len(x), lote):
        z = modelo(normalizar(x[i:i + lote], dev))[:, 0].float()
        r = torch.as_tensor(y[i:i + lote]).to(dev).bool()
        perda += F.binary_cross_entropy_with_logits(z, r.float(), reduction="sum").item()
        p = z > 0
        tot += torch.stack([(p & r).sum(), (p & ~r).sum(), (~p & r).sum(), (~p & ~r).sum()]).double()
    out = metricas.resumo(*[int(v) for v in tot.tolist()])
    out["perda"] = perda / y.size
    out["recortes"] = len(x)
    return out


def regra(modelo):
    """Transforma o modelo numa regra prever(a, b), como as do Dia 1, para usar com `mlsi.avaliar`."""

    def prever_ab(a, b):
        x = np.concatenate([a, b])[None]
        return prever(modelo, x)[0].numpy() > 0

    return prever_ab


# ---------------------------------------------------------------- treinar

class Historico:
    """O que aconteceu em cada época: losses de treino e de validação, IoU de validação, tempo."""

    def __init__(self):
        self.epoca, self.perda_treino, self.perda_val, self.iou_val, self.dice_val, self.iou_treino = [], [], [], [], [], []
        self.melhor_epoca, self.minutos, self.parametros = None, 0.0, 0

    def tabela(self):
        import pandas as pd

        d = {"época": self.epoca, "loss treino": self.perda_treino, "loss val": self.perda_val,
             "IoU val": self.iou_val, "Dice val": self.dice_val}
        if any(v is not None for v in self.iou_treino):
            d["IoU treino"] = self.iou_treino
        return pd.DataFrame(d).set_index("época").round(4)

    def __repr__(self):
        k = self.melhor_epoca
        return (f"Historico({len(self.epoca)} épocas em {self.minutos:.1f} min; última: loss val {self.perda_val[-1]:.3f}, "
                f"IoU val {self.iou_val[-1]:.3f}; menor loss val na época {k}: IoU val {self.iou_val[k - 1]:.3f})")


def treinar(modelo, treino, val, epocas: int = 10, lr: float = 1e-3, weight_decay: float = 0.0, lote: int = 16,
            passos_por_epoca: int | None = None, aumento=False, tamanho: int | None = None,
            early_stopping: bool = False, avaliar_treino: bool = False, semente: int = 0,
            mostrar_a_cada: int | None = None) -> Historico:
    """Treina `modelo` com entropia cruzada binária e AdamW. Devolve um `Historico`.

    treino, val: pares (x, y) de `carregar`. Em cada época: `passos_por_epoca` lotes de `lote` recortes
    (por padrão, uma passada pelo treino); depois mede a loss e o IoU na validação inteira.
    A loss de treino é a média das losses dos lotes da época (barata); com avaliar_treino=True mede-se
    de novo em todos os recortes de treino, com o modelo em modo de avaliação (só para poucos recortes).
    early_stopping=True: no fim, o modelo volta aos pesos da época com menor loss de validação.
    O modelo fica no dispositivo de `dispositivo()`.
    """
    torch.manual_seed(semente)
    np.random.seed(semente)
    dev = dispositivo()
    modelo.to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    carregador = lotes(*treino, lote=lote, aumento=aumento, tamanho=tamanho, passos=passos_por_epoca)
    h = Historico()
    h.parametros = n_parametros(modelo)
    melhor, t0 = None, time.time()
    mostrar_a_cada = mostrar_a_cada or max(1, epocas // 10)
    for ep in range(1, epocas + 1):
        modelo.train()
        soma, n = 0.0, 0
        for xb, yb in carregador:
            xb, yb = normalizar(xb, dev), yb.to(dev).float()
            perda = F.binary_cross_entropy_with_logits(modelo(xb)[:, 0], yb)
            opt.zero_grad()
            perda.backward()
            opt.step()
            soma, n = soma + perda.item(), n + 1
        va = avaliar(modelo, val)
        tr = avaliar(modelo, treino) if avaliar_treino else None
        h.epoca.append(ep)
        h.perda_treino.append(tr["perda"] if tr else soma / n)
        h.iou_treino.append(tr["IoU"] if tr else None)
        h.perda_val.append(va["perda"])
        h.iou_val.append(va["IoU"])
        h.dice_val.append(va["Dice"])
        if melhor is None or va["perda"] < melhor[0]:
            melhor = (va["perda"], ep, copy.deepcopy(modelo.state_dict()) if early_stopping else None)
        if ep % mostrar_a_cada == 0 or ep in (1, epocas):
            print(f"época {ep:3d}  loss treino {h.perda_treino[-1]:.3f}  |  loss val {va['perda']:.3f}  "
                  f"IoU val {va['IoU']:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    h.melhor_epoca = melhor[1]
    h.minutos = (time.time() - t0) / 60
    if early_stopping:
        modelo.load_state_dict(melhor[2])
        print(f"early stopping: de volta à época {melhor[1]} (menor loss de validação, {melhor[0]:.3f})")
    return h


def curvas(*historicos, nomes=None, titulo=None, iou=True):
    """Desenha as curvas da loss de treino (tracejado) e de validação (cheio) de um ou mais históricos,
    e o IoU de validação. O ponto marca a época com menor loss de validação."""
    import matplotlib.pyplot as plt

    cores = ["#3289CD", "#DF6E20", "#56A998", "#CF3086", "#E4AC16", "#4a4a4a"]
    nomes = nomes or [None] * len(historicos)
    fig, axs = plt.subplots(1, 2 if iou else 1, figsize=(12 if iou else 6.5, 4), squeeze=False)
    ax, ax2 = axs[0, 0], (axs[0, 1] if iou else None)
    for h, nome, cor in zip(historicos, nomes, cores):
        rot = f"{nome}: " if nome else ""
        ax.plot(h.epoca, h.perda_treino, "--", color=cor, label=f"{rot}treino")
        ax.plot(h.epoca, h.perda_val, "-", color=cor, label=f"{rot}validação")
        k = h.melhor_epoca
        ax.plot(k, h.perda_val[k - 1], "o", color=cor)
        if iou:
            ax2.plot(h.epoca, h.iou_val, "-", color=cor, label=f"{rot}validação")
            if any(v is not None for v in h.iou_treino):
                ax2.plot(h.epoca, h.iou_treino, "--", color=cor, label=f"{rot}treino")
    ax.set_xlabel("época"), ax.set_ylabel("loss (entropia cruzada)")
    ax.legend(fontsize=8)
    if iou:
        ax2.set_xlabel("época"), ax2.set_ylabel("IoU de campo")
        ax2.legend(fontsize=8)
    for a in axs[0]:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    if titulo:
        fig.suptitle(titulo)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- Dia 3: classificar o EuroSAT

# Média e desvio de cada canal (R, G, B, em [0, 1]) nas 21 600 imagens de treino do EuroSAT (partição dos slides).
MEDIA_EUROSAT = np.array([0.3443, 0.3802, 0.4077], np.float32)
DESVIO_EUROSAT = np.array([0.2030, 0.1371, 0.1157], np.float32)


def normalizar_eurosat(x, dev=None) -> torch.Tensor:
    """Imagens do EuroSAT (N, 3, 64, 64) em uint8 → float32 normalizado canal a canal (média 0, desvio 1 no treino)."""
    if not torch.is_tensor(x):
        x = torch.from_numpy(np.ascontiguousarray(x))
    if dev is not None:
        x = x.to(dev)
    m = torch.as_tensor(MEDIA_EUROSAT, device=x.device).view(1, 3, 1, 1)
    s = torch.as_tensor(DESVIO_EUROSAT, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255 - m) / s


@torch.no_grad()
def prever_classes(modelo, x, lote: int = 256) -> np.ndarray:
    """A classe prevista (a de maior logit) para cada imagem do EuroSAT x (N, 3, 64, 64) em uint8."""
    modelo.eval()
    dev = next(modelo.parameters()).device
    return torch.cat([modelo(normalizar_eurosat(x[i:i + lote], dev)).argmax(1).cpu()
                      for i in range(0, len(x), lote)]).numpy()


def treinar_classificador(modelo, x, y, i_treino, i_val, epocas: int = 15, lr: float = 1e-3, lote: int = 64,
                          perda=None, semente: int = 0) -> list[dict]:
    """Treina um classificador de imagens inteiras (EuroSAT) com AdamW, learning rate em cosseno e aumento de dados
    (rotações de 90° e espelho). `perda(z, y)` recebe os logits (N, 10) e as classes (N,); por padrão,
    F.cross_entropy. Mede a accuracy na validação no fim de cada época. Devolve a lista das épocas."""
    torch.manual_seed(semente)
    dev = dispositivo()
    modelo.to(dev)
    perda = perda or F.cross_entropy
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    passos = max(1, len(i_treino) // lote)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas * passos)
    g = np.random.default_rng(semente)
    yt = torch.as_tensor(y)
    hist, t0 = [], time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        soma = 0.0
        for _ in range(passos):
            i = g.choice(i_treino, lote)
            xb, yb = normalizar_eurosat(x[i], dev), yt[i].to(dev)
            k = int(g.integers(4))
            xb = torch.rot90(xb, k, (2, 3))
            if g.random() < 0.5:
                xb = xb.flip(3)
            l = perda(modelo(xb), yb)
            opt.zero_grad()
            l.backward()
            opt.step()
            sched.step()
            soma += l.item()
        acc = float((prever_classes(modelo, x[i_val]) == y[i_val]).mean())
        hist.append({"época": ep, "loss treino": soma / passos, "accuracy val": acc})
        print(f"época {ep:3d}  loss treino {soma / passos:.3f}  |  accuracy val {acc:.3f}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return hist


# ---------------------------------------------------------------- Dia 3: segmentação com 3 classes

@torch.no_grad()
def prever_mascara(modelo, x, lote: int = 16) -> np.ndarray:
    """A classe de cada píxel (0 fundo, 1 campo, 2 fronteira) para recortes x (N, 8, H, W) em uint16."""
    modelo.eval()
    dev = next(modelo.parameters()).device
    return torch.cat([modelo(normalizar(x[i:i + lote], dev)).argmax(1).to(torch.uint8).cpu()
                      for i in range(0, len(x), lote)]).numpy()


def avaliar_mascara(modelo, dados, lote: int = 16) -> dict:
    """Na partição inteira (contagens somadas antes de dividir): IoU de campo (classes 1 e 2 contra o fundo, como nos
    Dias 1 e 2), IoU da fronteira (classe 2) e campos encontrados (ver `metricas.campos`), como nos slides do Dia 3."""
    x, y = dados
    p = prever_mascara(modelo, x, lote)
    pc, rc = p >= 1, y >= 1
    pf, rf = p == 2, y == 2
    out = {"IoU de campo": (pc & rc).sum() / max((pc | rc).sum(), 1),
           "IoU da fronteira": (pf & rf).sum() / max((pf | rf).sum(), 1)}
    nr = npv = ach = 0
    for pi, yi in zip(p, y):
        a, b, c = metricas.campos(pi, yi)
        nr, npv, ach = nr + a, npv + b, ach + c
    out.update({"campos na referência": nr, "manchas previstas": npv, "campos encontrados": ach,
                "% campos encontrados": 100 * ach / max(nr, 1), "recortes": len(x)})
    return {k: float(v) if isinstance(v, (np.floating, float)) else int(v) for k, v in out.items()}


def treinar_mascara(modelo, treino, perda, epocas: int = 10, lr: float = 1e-3, lote: int = 16,
                    passos_por_epoca: int | None = None, tamanho: int | None = None, semente: int = 0) -> list[dict]:
    """Treina uma rede de 3 classes (saída (N, 3, H, W)) com AdamW, learning rate em cosseno e aumento de dados.
    `perda(z, y)` recebe os logits (N, 3, H, W) e a máscara (N, H, W) com 0, 1, 2. Devolve a loss de cada época.
    (Para poupar tempo, não mede a validação em cada época: use `avaliar_mascara` no fim.)"""
    torch.manual_seed(semente)
    np.random.seed(semente)
    dev = dispositivo()
    modelo.to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    carregador = lotes(*treino, lote=lote, aumento=True, tamanho=tamanho, passos=passos_por_epoca)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas * len(carregador))
    hist, t0 = [], time.time()
    for ep in range(1, epocas + 1):
        modelo.train()
        soma, n = 0.0, 0
        for xb, yb in carregador:
            xb, yb = normalizar(xb, dev), yb.to(dev).long()
            l = perda(modelo(xb), yb)
            opt.zero_grad()
            l.backward()
            opt.step()
            sched.step()
            soma, n = soma + l.item(), n + 1
        hist.append({"época": ep, "loss treino": soma / n})
        print(f"época {ep:3d}  loss treino {soma / n:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return hist
