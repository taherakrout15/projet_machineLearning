"""Entraîne les deux modèles locaux (mode simulé) et les enregistre dans modeles/.

  python -m scripts.entrainer
"""
from sklearn.model_selection import cross_val_score

from app import modele_local


def main():
    textes, etiquettes = modele_local.charger_donnees()
    print(f"Données d'entraînement : {len(textes)} SMS, {len(set(etiquettes))} catégories")
    for nom in modele_local.MODELES_LOCAUX:
        scores = cross_val_score(modele_local.construire_pipeline(nom), textes, etiquettes, cv=5)
        modele_local.entrainer(nom)
        print(f"  {nom:6} : validation croisée (5 plis) = {scores.mean():.0%}  -> modeles/{nom}.joblib")


if __name__ == "__main__":
    main()
