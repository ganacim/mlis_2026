# Machine Learning e Segmentação de Imagens · 2026

Material prático do curso: notebooks, a biblioteca do curso (`mlsi`) e o script que baixa os dados.

Ao longo da semana trabalhamos sempre sobre o mesmo problema: **onde estão os campos agrícolas numa imagem de satélite?**
Os dados são recortes Sentinel-2 do [Fields of The World](https://source.coop/kerner-lab/fields-of-the-world) (FTW),
de Espanha, da África do Sul e dos Açores, com as máscaras dos campos desenhadas por pessoas.

## 1. Preparar o ambiente (uma vez)

É preciso o **Python 3.10 ou mais recente** e o `git`. Num terminal:

```bash
git clone https://github.com/ganacim/mlis_2026.git
cd mlis_2026
python -m venv .venv
```

Ativar o ambiente (sempre que abrires um terminal novo):

| Sistema | Comando |
|---|---|
| Linux / macOS | `source .venv/bin/activate` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (cmd) | `.venv\Scripts\activate.bat` |

Instalar os pacotes e a biblioteca do curso:

```bash
pip install -r requirements.txt
```

> Se usas o [uv](https://docs.astral.sh/uv/): `uv venv` e `uv pip install -r requirements.txt` fazem o mesmo, mais depressa.

## 2. Baixar os dados

```bash
python baixar_dados.py --particoes val test   # chega para o Dia 1 (~400 recortes, ~0,5 GB)
python baixar_dados.py                        # tudo (~2400 recortes, ~2,7 GB): preciso a partir do Dia 2
python baixar_dados.py --agua --particoes val test   # água (Sen1Floods11, ~180 recortes, ~0,4 GB): extra do Dia 1
python baixar_dados.py --eurosat                     # EuroSAT RGB (27 000 imagens 64 × 64, ~90 MB): Dia 3
python baixar_dados.py --sam small                   # pesos do SAM 2.1 small (~185 MB): Dia 4
```

O script pode ser interrompido e repetido: o que já está baixado não volta a ser baixado.
Os ficheiros ficam em `dados/ftw/`, `dados/sen1floods11/`, `dados/eurosat/` e `dados/modelos/`.

## 3. Verificar

```bash
jupyter lab
```

Abre `notebooks/00_verificar_ambiente.ipynb` e corre todas as células. No fim deves ver **"Tudo pronto"**.

## 4. PyTorch (antes do Dia 2)

O PyTorch instala-se à parte, porque o comando depende da tua máquina. Com o ambiente ativado:

| Máquina | Comando |
|---|---|
| GPU NVIDIA (Linux ou Windows) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |
| Mac (Apple Silicon) | `pip install torch torchvision` |
| Sem GPU | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |

Se tiveres dúvidas, a página [pytorch.org/get-started](https://pytorch.org/get-started/locally/) dá o comando certo para o teu sistema.
Depois volta a correr o notebook de verificação: a última parte diz se o PyTorch vê a GPU.

## 5. Antes do Dia 2

O Dia 2 treina redes com os recortes de treino. Antes da aula:

- baixar **todos** os recortes (`python baixar_dados.py`, ~2,7 GB): o treino é usado pela primeira vez;
- instalar o PyTorch (secção 4); o `torchvision` não é preciso no Dia 2, mas é nos dias seguintes;
- ter as métricas do Dia 1 completas em `mlsi/metricas.py` (o placar do Dia 2 usa-as).

O notebook do Dia 2 lê o treino inteiro para a memória (~2 GB de RAM). Com uma GPU, cada treino leva de segundos a
poucos minutos. Sem GPU, o notebook passa sozinho para uma versão leve (menos recortes, pedaços de 128 × 128 e menos
épocas), mais lenta mas possível.

## 6. Antes do Dia 3

- baixar o EuroSAT (`python baixar_dados.py --eurosat`, ~90 MB);
- ter o `torchvision` instalado (secção 4): o notebook usa a ResNet34 da ImageNet, cujos pesos (~85 MB) o `torchvision`
  baixa sozinho na primeira vez (é preciso internet nesse momento).

Com uma GPU, o notebook do Dia 3 treina três redes em cerca de 5 minutos no total. Sem GPU, usa uma versão leve.

## 7. Antes do Dia 4

O Dia 4 usa o **SAM 2.1** (Segment Anything 2.1, da Meta). Com o ambiente ativado e o PyTorch já instalado (secção 4):

```bash
pip install setuptools wheel
pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
python baixar_dados.py --sam small
```

- É preciso o `git` e internet. O `--no-build-isolation` faz o `pip` usar o PyTorch que já tens (sem ele, baixaria
  outra cópia do PyTorch só para instalar o pacote). Se aparecer um aviso sobre a extensão CUDA do SAM 2 não ter sido
  compilada, podes ignorar: não é usada aqui. Se a instalação falhar no Windows, tenta
  `set SAM2_BUILD_CUDA=0` (cmd) ou `$env:SAM2_BUILD_CUDA=0` (PowerShell) antes do `pip install`.
- **Qual tamanho.** O notebook usa o `small` (46 M parâmetros; ~2,5 GB de memória da GPU para prever, um pouco mais
  para afinar o decodificador). Numa GPU com pouca memória, o `tiny` (`--sam tiny`, 39 M) serve. Os slides usaram o
  `large` (`--sam large`, 224 M, ~900 MB a baixar; ~3 GB para prever e ~11 GB para afinar o decodificador).
- Sem GPU, o SAM também corre no processador, mas devagar (alguns segundos por imagem): o notebook usa sozinho uma
  versão leve, com menos recortes.

## Organização

```
aulas/                 os slides de cada dia (abrir aulas/dia1/index.html no navegador)
baixar_dados.py        baixa os recortes do curso da fonte oficial
dados/recortes.csv     a lista dos recortes do curso (país, recorte, partição: train / val / test)
dados/sen1floods11.csv a lista dos recortes de água (Sen1Floods11, partições oficiais)
mlsi/                  a biblioteca do curso
  dados.py             ler recortes e percorrer partições
  visual.py            cor verdadeira, falsa cor, máscaras, mapa de erros
  metricas.py          precisão, sensibilidade, IoU, Dice; avaliar uma regra numa partição; placar; campos encontrados
  treino.py            Dia 2 em diante (PyTorch): Dataset, normalização, laço de treino, curvas, avaliar uma rede;
                       Dia 3: classificar o EuroSAT e treinar/avaliar redes com 3 classes
  sam.py               Dia 4: o SAM 2.1 (carregar, prompts com pontos e caixas, figuras, afinar o decodificador)
  verificar.py         testes para os exercícios
notebooks/             um notebook por dia
```

Os slides funcionam sem internet: basta abrir o `index.html` de cada dia no navegador (tecla F para ecrã inteiro).

Nos notebooks, os exercícios estão marcados com ✏️ e as partes por completar com `raise NotImplementedError`.

## Dados e atribuição

Os recortes são do **Fields of The World**: H. Kerner et al., *Fields of The World: A Machine Learning Benchmark Dataset
for Global Agricultural Field Boundary Segmentation* (2024), disponível em
[source.coop/kerner-lab/fields-of-the-world](https://source.coop/kerner-lab/fields-of-the-world).
As imagens são do Sentinel-2 (programa Copernicus, ESA). A licença das máscaras varia por país; algumas (por exemplo,
Portugal e África do Sul) só permitem uso não comercial. Aqui são usadas só para fins educativos.

Os recortes de água são do **Sen1Floods11**: D. Bonafilia et al., *Sen1Floods11: a georeferenced dataset to train
and test deep learning flood algorithms for Sentinel-1*, CVPR Workshops (2020),
[github.com/cloudtostreet/Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), licença CC-BY-4.0.

O **SAM 2.1** é da Meta: N. Ravi et al., *SAM 2: Segment Anything in Images and Videos* (2024), e A. Kirillov et al.,
*Segment Anything*, ICCV (2023); código e pesos em [github.com/facebookresearch/sam2](https://github.com/facebookresearch/sam2),
licença Apache 2.0.

As imagens de classificação do Dia 3 são do **EuroSAT**: P. Helber et al., *EuroSAT: A Novel Dataset and Deep Learning
Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS 12(7) (2019),
[github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT), licença MIT. A foto da gata (Chelsea) vem com o
scikit-image.

O código deste repositório está em domínio público (CC0, ver `LICENSE`).
