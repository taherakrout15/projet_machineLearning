"""Modèle local (mode simulé) : TF-IDF sur les caractères + un classifieur scikit-learn.

Deux classifieurs sont proposés pour la comparaison « une seule variable » :
  - logreg : régression logistique
  - nb     : Naive Bayes multinomial
Tout le reste (données, découpage du texte en n-grammes) est identique.
"""
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .config import DOSSIER_DATA, DOSSIER_MODELES

MODELES_LOCAUX = ("logreg", "nb")


def charger_donnees(fichier: str = "entrainement.jsonl") -> tuple[list[str], list[str]]:
    textes, etiquettes = [], []
    with open(DOSSIER_DATA / fichier, encoding="utf-8") as f:
        for ligne in f:
            if ligne.strip():
                ex = json.loads(ligne)
                textes.append(ex["texte"])
                etiquettes.append(ex["categorie"])
    return textes, etiquettes


def construire_pipeline(nom: str) -> Pipeline:
    vectoriseur = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True)
    if nom == "logreg":
        classifieur = LogisticRegression(C=10, max_iter=2000)
    elif nom == "nb":
        classifieur = MultinomialNB(alpha=0.1)
    else:
        raise ValueError(f"Modèle local inconnu : {nom} (choix : {MODELES_LOCAUX})")
    return Pipeline([("tfidf", vectoriseur), ("clf", classifieur)])


def entrainer(nom: str) -> Pipeline:
    textes, etiquettes = charger_donnees()
    pipeline = construire_pipeline(nom)
    pipeline.fit(textes, etiquettes)
    DOSSIER_MODELES.mkdir(exist_ok=True)
    joblib.dump(pipeline, DOSSIER_MODELES / f"{nom}.joblib")
    return pipeline


def charger(nom: str) -> Pipeline:
    chemin = DOSSIER_MODELES / f"{nom}.joblib"
    if not chemin.exists():
        return entrainer(nom)  # premier lancement : on entraîne automatiquement
    return joblib.load(chemin)
