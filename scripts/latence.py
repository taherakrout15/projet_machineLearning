"""Latence mesurée sur 20 appels à POST /analyser : minimum, médiane, maximum.

  python -m scripts.latence                         (API lancée dans le script, TestClient)
  python -m scripts.latence --url http://127.0.0.1:8000   (API déjà lancée avec uvicorn)
"""
import argparse
import statistics
import time

from app.config import DOSSIER_RESULTATS
from scripts.mesurer import lire_jsonl

N_APPELS = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="URL d'une API déjà lancée")
    args = parser.parse_args()

    if args.url:
        import httpx
        client = httpx.Client(base_url=args.url, timeout=60)
        cible = args.url
    else:
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        cible = "TestClient (dans le même processus)"

    infos = client.get("/sante").json()  # 1er appel : charge le modèle (non compté)
    textes = [e["texte"] for e in lire_jsonl("test.jsonl")][:N_APPELS]

    durees, erreurs = [], 0
    for texte in textes:
        debut = time.perf_counter()
        reponse = client.post("/analyser", json={"texte": texte})
        durees.append((time.perf_counter() - debut) * 1000)
        erreurs += reponse.status_code != 200

    lignes = [
        f"Latence de POST /analyser sur {N_APPELS} appels — cible : {cible}",
        f"Mode : {infos['mode']}  modèle : {infos['modele']}",
        f"  minimum : {min(durees):8.1f} ms",
        f"  médiane : {statistics.median(durees):8.1f} ms",
        f"  maximum : {max(durees):8.1f} ms",
        f"  erreurs HTTP : {erreurs}/{N_APPELS}",
    ]
    print("\n".join(lignes))
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    (DOSSIER_RESULTATS / f"latence_{infos['mode']}.txt").write_text("\n".join(lignes), encoding="utf-8")


if __name__ == "__main__":
    main()
