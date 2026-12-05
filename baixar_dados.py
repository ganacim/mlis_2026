"""Baixa os recortes do curso (Fields of The World) direto da fonte oficial (source.coop).

Uso:
    python baixar_dados.py                    # todos os recortes do curso (~2400, ~2,7 GB)
    python baixar_dados.py --particoes val test   # só validação e teste (~400, ~0,5 GB): chega para o Dia 1
    python baixar_dados.py --limite 5         # só 5 recortes de cada partição, para testar

Pode ser interrompido e repetido: os ficheiros que já estão completos não voltam a ser baixados.
"""

import argparse
import csv
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://data.source.coop/kerner-lab/fields-of-the-world"
PASTAS = ["s2_images/window_a", "s2_images/window_b", "label_masks/semantic_3class"]
RAIZ = Path(__file__).resolve().parent
LISTA = RAIZ / "dados" / "recortes.csv"
DESTINO = RAIZ / "dados" / "ftw"


def baixar(url: str, destino: Path, tentativas: int = 4) -> None:
    if destino.exists() and destino.stat().st_size > 0:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".part")
    for i in range(tentativas):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(destino)
            return
        except Exception:
            if i == tentativas - 1:
                raise
            time.sleep(2 ** i)


def baixar_recorte(pais: str, aoi: str) -> None:
    for pasta in PASTAS:
        baixar(f"{BASE}/{pais}/{pasta}/{aoi}.tif", DESTINO / pais / pasta / f"{aoi}.tif")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--particoes", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--limite", type=int, default=None, help="no máximo N recortes por partição")
    p.add_argument("--fios", type=int, default=8, help="downloads em paralelo")
    args = p.parse_args()

    with open(LISTA, newline="") as f:
        linhas = [r for r in csv.DictReader(f) if r["particao"] in args.particoes]
    if args.limite:
        por_part: dict[str, list] = {}
        for r in linhas:
            por_part.setdefault(r["particao"], []).append(r)
        linhas = [r for rs in por_part.values() for r in rs[: args.limite]]

    print(f"A baixar {len(linhas)} recortes ({', '.join(args.particoes)}) para {DESTINO}")
    falhas = []
    with ThreadPoolExecutor(args.fios) as ex:
        futuros = {ex.submit(baixar_recorte, r["pais"], r["aoi_id"]): r for r in linhas}
        for i, fut in enumerate(as_completed(futuros), 1):
            r = futuros[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                falhas.append((r["pais"], r["aoi_id"], e))
            if i % 20 == 0 or i == len(linhas):
                print(f"\r  {i}/{len(linhas)}", end="", flush=True)
    print()
    if falhas:
        print(f"{len(falhas)} recortes falharam (volta a correr o script para tentar outra vez):")
        for pais, aoi, e in falhas[:10]:
            print(f"  {pais}/{aoi}: {e}")
        sys.exit(1)
    print("Pronto.")


if __name__ == "__main__":
    main()
