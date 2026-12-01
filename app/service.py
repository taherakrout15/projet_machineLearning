"""Le cœur de l'analyse : modèle -> règles métier -> décision.

Utilisé à la fois par l'API (main.py) et par les scripts de mesure,
pour que les mesures portent exactement sur le même code que l'API.
"""
from .regles import appliquer_regles, decider
from .schemas import ReponseAnalyse


def analyser(texte: str, fournisseur, seuil: float) -> ReponseAnalyse:
    sortie = fournisseur.classer(texte)                              # 1. avis du modèle (validé par Pydantic)
    categorie, risque, regle = appliquer_regles(texte, sortie)       # 2. règles métier
    decision = decider(categorie, sortie.confiance, regle, seuil)    # 3. décision finale
    return ReponseAnalyse(
        categorie=categorie,
        risque=risque,
        confiance=sortie.confiance,
        decision=decision,
        explication=sortie.explication,
        regle_appliquee=regle,
        modele=fournisseur.nom,
        seuil=seuil,
    )
