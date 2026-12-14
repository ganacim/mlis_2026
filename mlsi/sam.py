"""O SAM 2.1 (Segment Anything 2.1, Meta) no FTW: Dia 4.

Precisa do PyTorch e do pacote `sam2` (ver o README) e de um checkpoint em dados/modelos/
(`python baixar_dados.py --sam small`).

Uso típico:

    from mlsi import sam
    pred = sam.carregar("small")                    # o modelo, pronto para receber prompts
    a, b, m = mlsi.ler_recorte(*mlsi.RECORTE_DA_AULA)
    img = sam.imagem(b)                             # o RGB da janela B, como na aula
    sam.codificar(pred, img)                        # o codificador de imagem: uma vez por imagem (a parte cara)
    mascaras, iou_prev = sam.prever(pred, [[113, 104]], [1])   # um clique: 3 máscaras e o IoU previsto de cada

Convenções (as da aula):
  - a entrada do SAM é o RGB da janela B (primavera), com o realce 2–98 % comum às 3 bandas;
  - um campo da referência é uma mancha da classe 1 (píxeis de campo que se tocam) com pelo menos 16 píxeis,
    a mesma regra dos "campos encontrados" do Dia 3; encontrado = IoU > 0,5;
  - pontos em (x, y) = (coluna, linha); caixas em (x0, y0, x1, y1).
"""

import contextlib
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .dados import RAIZ

MODELOS = Path(os.environ.get("MLSI_MODELOS", RAIZ / "dados" / "modelos"))

# tamanho: (checkpoint, configuração do sam2, parâmetros em milhões)
TAMANHOS = {
    "tiny": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml", 38.9),
    "small": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml", 46.0),
    "large": ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml", 224.4),
}
AREA_MIN = 16


# ---------------------------------------------------------------- modelo

def carregar(tamanho: str = "small", dev=None):
    """O SAM 2.1 pronto a receber prompts (um `SAM2ImagePredictor`). O modelo fica em `pred.model`."""
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as e:
        raise ImportError("Falta o pacote sam2: ver a secção 'Antes do Dia 4' do README.") from e
    arq, cfg, _ = TAMANHOS[tamanho]
    ckpt = MODELOS / arq
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} não existe. Já correste `python baixar_dados.py --sam {tamanho}`?")
    if dev is None:
        from .treino import dispositivo
        dev = dispositivo()
    modelo = build_sam2(cfg, str(ckpt), device=str(dev))
    return SAM2ImagePredictor(modelo)


def n_parametros(pred) -> dict:
    """Parâmetros (em milhões) das três peças: codificador de imagem, codificador de prompt, decodificador."""
    m = pred.model
    conta = lambda mod: sum(p.numel() for p in mod.parameters()) / 1e6  # noqa: E731
    return {"codificador de imagem": conta(m.image_encoder), "codificador de prompt": conta(m.sam_prompt_encoder),
            "decodificador": conta(m.sam_mask_decoder)}


# ---------------------------------------------------------------- dados

def imagem(b: np.ndarray) -> np.ndarray:
    """O RGB da janela B (bandas B04, B03, B02) como o SAM espera: (H, W, 3) em uint8.
    Realce 2–98 % comum às 3 bandas (o mesmo de `visual.rgb`)."""
    x = np.asarray(b[:3], np.float32)
    lo, hi = np.percentile(x, [2, 98])
    x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    return (np.moveaxis(x, 0, -1) * 255).round().astype(np.uint8)


def objetos(mascara: np.ndarray, area_min: int = AREA_MIN) -> list[np.ndarray]:
    """Os campos da referência: cada mancha da classe 1 com pelo menos `area_min` píxeis, como máscara (H, W) booleana."""
    lab, n = ndimage.label(np.asarray(mascara) == 1)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    return [lab == i for i in range(1, n + 1) if area[i] >= area_min]


def caixa(m: np.ndarray) -> list[float]:
    """A caixa (x0, y0, x1, y1) que contém a máscara m."""
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU entre duas máscaras booleanas."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float((a & b).sum() / max((a | b).sum(), 1))


# ---------------------------------------------------------------- prompts

def _contexto(pred):
    """Na GPU NVIDIA, contas em bfloat16 (metade da memória, como na aula), se a placa suportar."""
    dev = pred.model.device
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.inference_mode()
def codificar(pred, img) -> None:
    """O codificador de imagem: calcula as features da imagem (a parte cara, uma vez por imagem).
    Depois, cada prompt só passa pelo codificador de prompt e pelo decodificador (`prever`)."""
    with _contexto(pred):
        pred.set_image(img)


@torch.inference_mode()
def prever(pred, pontos=None, rotulos=None, caixas=None, multimask: bool = True, lote: int = 32):
    """Máscaras para K prompts na imagem já dada a `codificar`.

    pontos (K, P, 2) e rotulos (K, P) (1 positivo, 0 negativo), ou caixas (K, 4): K prompts, cada um com P pontos.
    Um prompt só também serve: pontos (P, 2) e rotulos (P,), ou uma caixa (4,).
    Os prompts passam pelo decodificador de `lote` em `lote` (para caber em GPUs pequenas).
    Devolve (máscaras (K, C, H, W) booleanas, IoU previsto (K, C)), com C = 3 (multimask) ou 1."""
    if caixas is not None:
        caixas = np.asarray(caixas, np.float32).reshape(-1, 4)
        k = len(caixas)
    else:
        pontos, rotulos = np.asarray(pontos, np.float32), np.asarray(rotulos, np.int32)
        if pontos.ndim == 2:
            pontos, rotulos = pontos[None], rotulos.reshape(1, -1)
        k = len(pontos)
    H, W = pred._orig_hw[-1]
    ms, ss = [], []
    with _contexto(pred):
        for i in range(0, k, lote):
            if caixas is not None:
                m, s, _ = pred.predict(box=caixas[i:i + lote], multimask_output=multimask)
            else:
                m, s, _ = pred.predict(point_coords=pontos[i:i + lote], point_labels=rotulos[i:i + lote],
                                       multimask_output=multimask)
            n = min(lote, k - i)
            ms.append(m.reshape(n, -1, H, W) > 0)
            ss.append(s.reshape(n, -1))
    return np.concatenate(ms), np.concatenate(ss)


def gerador_automatico(pred, **kw):
    """O modo automático do SAM (uma grade de 32 × 32 cliques, filtro pelo IoU previsto > 0,8 e pela estabilidade)."""
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    return SAM2AutomaticMaskGenerator(pred.model, **kw)


def automatico(gerador, img) -> list[np.ndarray]:
    """As máscaras do modo automático numa imagem (lista de máscaras booleanas)."""
    with _contexto(gerador.predictor):
        return [r["segmentation"] for r in gerador.generate(img)]


# ---------------------------------------------------------------- figuras

def cores(n: int, semente: int = 0) -> np.ndarray:
    return np.random.default_rng(semente).uniform(0.15, 1, (n, 3))


def sobrepor(img, mascaras, alfa: float = 0.55, semente: int = 0) -> np.ndarray:
    """A imagem com cada máscara pintada de uma cor (as maiores por baixo)."""
    out = np.asarray(img, np.float32) / 255 if np.asarray(img).dtype == np.uint8 else np.array(img, np.float32)
    ordem = sorted(range(len(mascaras)), key=lambda i: -np.sum(mascaras[i]))
    c = cores(len(mascaras), semente)
    for i in ordem:
        m = np.asarray(mascaras[i], bool)
        out[m] = (1 - alfa) * out[m] + alfa * c[i]
    return out


def contorno(ax, m, cor="white", estilo="--", largura=1.2):
    """Desenha o contorno de uma máscara."""
    ax.contour(np.asarray(m, float), levels=[0.5], colors=[cor], linestyles=estilo, linewidths=largura)


def desenhar_prompts(ax, pontos=None, rotulos=None, caixa_=None):
    """★ verde para cliques positivos, ✖ vermelho para negativos, retângulo para a caixa."""
    if pontos is not None:
        for (x, y), l in zip(np.asarray(pontos).reshape(-1, 2), np.asarray(rotulos).ravel()):
            if l == 1:
                ax.plot(x, y, "*", ms=16, mec="black", mfc="#56A998", mew=1.2)
            else:
                ax.plot(x, y, "X", ms=12, mec="black", mfc="#CF3086", mew=1.2)
    if caixa_ is not None:
        x0, y0, x1, y1 = caixa_
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#E4AC16", lw=2))


# ---------------------------------------------------------------- afinar o decodificador

@torch.no_grad()
def features(pred, imgs, lote: int = 4) -> dict:
    """As features do codificador de imagem para várias imagens (calculadas uma vez: o codificador fica congelado)."""
    emb, hr0, hr1 = [], [], []
    for i in range(0, len(imgs), lote):
        with _contexto(pred):
            pred.set_image_batch(list(imgs[i:i + lote]))
        f = pred._features
        emb.append(f["image_embed"].float())
        hr0.append(f["high_res_feats"][0].float())
        hr1.append(f["high_res_feats"][1].float())
    pred.reset_predictor()
    return {"emb": torch.cat(emb), "hr": [torch.cat(hr0), torch.cat(hr1)], "hw": imgs[0].shape[:2]}


def decodificar(pred, feats, i, pontos=None, rotulos=None, caixas=None, multimask=True):
    """O codificador de prompt e o decodificador (com gradiente) para K prompts na imagem i de `feats`.
    Pontos e caixas em píxeis da imagem. Devolve logits (K, C, 256, 256) e IoU previsto (K, C)."""
    m = pred.model
    dev = feats["emb"].device
    tr = pred._transforms
    H, W = feats["hw"]
    if caixas is not None:
        c = tr.transform_boxes(torch.as_tensor(caixas, dtype=torch.float32, device=dev), normalize=True, orig_hw=(H, W))
        pts = c.reshape(-1, 2, 2)
        lab = torch.tensor([[2, 3]], dtype=torch.int, device=dev).repeat(len(pts), 1)
    else:
        pts = tr.transform_coords(torch.as_tensor(pontos, dtype=torch.float32, device=dev), normalize=True, orig_hw=(H, W))
        lab = torch.as_tensor(rotulos, dtype=torch.int, device=dev)
    sp, de = m.sam_prompt_encoder(points=(pts, lab), boxes=None, masks=None)
    logits, s, _, _ = m.sam_mask_decoder(
        image_embeddings=feats["emb"][i:i + 1], image_pe=m.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=multimask,
        repeat_image=len(pts) > 1, high_res_features=[h[i:i + 1] for h in feats["hr"]])
    return logits, s


def prompts_ao_acaso(refs, rng):
    """Para cada campo: um clique ao acaso no interior (a ≥ 2 píxeis da borda) ou a caixa com ruído (metade cada),
    como na afinação da aula. Devolve (cliques {j: [x, y]}, caixas {j: [x0, y0, x1, y1]})."""
    cliques, caixas = {}, {}
    for j, r in enumerate(refs):
        if rng.random() < 0.5:
            d = ndimage.distance_transform_edt(np.pad(r, 1))[1:-1, 1:-1]
            ys, xs = np.nonzero(d >= min(2, d.max()))
            k = rng.integers(len(xs))
            cliques[j] = [xs[k] + 0.5, ys[k] + 0.5]
        else:
            x0, y0, x1, y1 = caixa(r)
            ruido = min(0.1 * max(x1 - x0, y1 - y0), 8)
            caixas[j] = np.clip(np.array([x0, y0, x1, y1]) + rng.normal(0, ruido / 2, 4), 0, r.shape[0]).tolist()
    return cliques, caixas


def afinar_decodificador(pred, feats, mascaras, perda, passos: int = 400, lote: int = 4, K: int = 8,
                         lr: float = 1e-4, semente: int = 0) -> list[float]:
    """Treina só o decodificador do SAM (o codificador de imagem e o de prompt ficam congelados), com as features
    pré-calculadas. A cada passo: `lote` recortes, até K campos de cada, metade com um clique ao acaso no interior e
    metade com a caixa com ruído (a receita da aula, sem o aumento de dados).
    `perda(logits, alvo, iou_prev)`: logits (K, C, 256, 256), alvo (K, 256, 256) em 0/1, iou_prev (K, C).
    Devolve a perda de cada passo."""
    m = pred.model
    dev = feats["emb"].device
    rng = np.random.default_rng(semente)
    torch.manual_seed(semente)
    for p in m.parameters():
        p.requires_grad_(False)
    params = list(m.sam_mask_decoder.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=passos, pct_start=0.05)
    refs_todos = [objetos(y) for y in mascaras]
    m.sam_mask_decoder.train()
    hist, t0 = [], time.time()
    for passo in range(passos):
        perdas = []
        for i in rng.choice(len(mascaras), lote, replace=len(mascaras) < lote):
            refs = refs_todos[i]
            if not refs:
                continue
            refs = [refs[j] for j in rng.permutation(len(refs))[:K]]
            cliques, caixas = prompts_ao_acaso(refs, rng)
            for js, kw in ((list(cliques), {"pontos": [[cliques[j]] for j in cliques], "rotulos": [[1]] * len(cliques)}),
                           (list(caixas), {"caixas": [caixas[j] for j in caixas], "multimask": False})):
                if not js:
                    continue
                with _contexto(pred):  # bfloat16 na GPU NVIDIA: metade da memória
                    logits, s = decodificar(pred, feats, i, **kw)
                alvo = torch.from_numpy(np.stack([refs[j] for j in js])).float().to(dev)
                alvo = F.interpolate(alvo[:, None], size=logits.shape[-2:], mode="area")[:, 0]
                perdas.append(perda(logits.float(), (alvo > 0.5).float(), s.float()))
        if not perdas:
            continue
        loss = torch.stack(perdas).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        hist.append(loss.item())
        if (passo + 1) % 50 == 0 or passo + 1 == passos:
            print(f"passo {passo + 1:4d}/{passos}  perda {np.mean(hist[-50:]):.3f}  ({time.time() - t0:.0f} s)", flush=True)
    m.sam_mask_decoder.eval()
    for p in params:
        p.requires_grad_(False)
    return hist
