"""Comparaison en changeant UNE SEULE variable : le modèle.

  Mode simulé : python -m scripts.comparer --a logreg --b nb
  Mode réel   : python -m scripts.comparer --mode reel --a llama-3.1-8b-instant --b llama-3.3-70b-versatile

Tout le reste est identique : même jeu de test, mêmes règles métier, même seuil.
L'écart est exprimé en NOMBRE D'EXEMPLES.
"""
import argparse
import os

from app.config import DOSSIER_RESULTATS, lire_config
from app.fournisseurs import creer_fournisseur
from scripts.mesurer import Rapport, bilan_seuil, lire_jsonl, predire_tout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simule", "reel"])
    parser.add_argument("--a", default="logreg")
    parser.add_argument("--b", default="nb")
    parser.add_argument("--seuil", type=float, help="par défaut : SEUIL du fichier .env")
    args = parser.parse_args()
    if args.mode:
        os.environ["MODE"] = args.mode
    config = lire_config()
    seuil = args.seuil if args.seuil is not None else config.seuil
    exemples = lire_jsonl("test.jsonl")

    fa, fb = creer_fournisseur(config, args.a), creer_fournisseur(config, args.b)
    ra, rb = predire_tout(fa, exemples), predire_tout(fb, exemples)
    rap = Rapport()
    rap(f"Comparaison A={fa.nom}  vs  B={fb.nom}  (mode {config.mode}, seuil {seuil}, {len(exemples)} exemples)")
    rap("Variable changée : le modèle uniquement (mêmes données, mêmes règles, même seuil).\n")

    rap(f"  {'id':>3}  {'attendue':18} {'A':18} {'B':18}")
    gagnes_b, perdus_b = 0, 0
    for x, y in zip(ra, rb):
        ok_a, ok_b = x["predite"] == x["categorie"], y["predite"] == y["categorie"]
        if ok_a != ok_b:
            gagnes_b += ok_b and not ok_a
            perdus_b += ok_a and not ok_b
            rap(f"  {x['id']:>3}  {x['categorie']:18} {str(x['predite']) + (' ✓' if ok_a else ' ✗'):18} "
                f"{str(y['predite']) + (' ✓' if ok_b else ' ✗'):18}")

    justes_a = sum(x["predite"] == x["categorie"] for x in ra)
    justes_b = sum(y["predite"] == y["categorie"] for y in rb)
    rap(f"\n  Catégorie juste : A = {justes_a}/{len(ra)}   B = {justes_b}/{len(rb)}")
    rap(f"  Écart : {justes_a - justes_b:+d} exemples en faveur de A "
        f"(B gagne {gagnes_b} exemples, B perd {perdus_b} exemples)")

    ba, bb = bilan_seuil(ra, seuil), bilan_seuil(rb, seuil)
    rap(f"\n  Décisions au seuil {seuil} :")
    rap(f"    A : {ba['justes']} justes, {ba['erreurs']} erreurs automatiques, {ba['revues']} revues")
    rap(f"    B : {bb['justes']} justes, {bb['erreurs']} erreurs automatiques, {bb['revues']} revues")
    rap(f"    Écart d'erreurs automatiques : {bb['erreurs'] - ba['erreurs']:+d} exemples (B par rapport à A)")

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    fichier = DOSSIER_RESULTATS / f"comparaison_{config.mode}_{args.a}_vs_{args.b}.txt".replace("/", "-")
    fichier.write_text("\n".join(rap.lignes), encoding="utf-8")
    print(f"\nRésultats écrits dans resultats/{fichier.name}")


if __name__ == "__main__":
    main()
