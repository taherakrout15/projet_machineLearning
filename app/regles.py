"""Règles métier : elles DÉCIDENT à la place du modèle.

Le modèle donne un avis (catégorie + confiance). Mais certaines situations sont
tellement claires qu'on ne laisse pas le modèle décider :

  R1 « demande_de_code »  : le message demande d'envoyer un code, un mot de passe,
                            un PIN ou un numéro de carte  -> toujours ARNAQUE.
                            (aucune banque ni aucun proche honnête ne fait ça)
  R2 « lien_imitation »   : le message cite une marque (banque, poste, opérateur...)
                            ET contient un lien qui n'est pas un domaine officiel
                            -> toujours ARNAQUE.
"""
import json
import re
from typing import Optional
from urllib.parse import urlparse

from .config import DOSSIER_DATA
from .schemas import Categorie, Decision, SortieModele

with open(DOSSIER_DATA / "domaines.json", encoding="utf-8") as f:
    _DOMAINES = json.load(f)

DOMAINES_OFFICIELS: list[str] = _DOMAINES["officiels"]
DOMAINES_MALVEILLANTS: list[str] = _DOMAINES["malveillants_connus"]
MARQUES: list[str] = _DOMAINES["marques"]
RACCOURCISSEURS = ["bit.ly", "tinyurl.com", "cutt.ly", "t.co"]

# Un lien = des mots séparés par des points, terminé par une extension en lettres (.com, .tn ...)
_REGEX_LIEN = re.compile(r"(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s]*)?", re.IGNORECASE)

_SECRETS = r"(?:code|codes|mot de passe|pin|identifiant|num[ée]ro de (?:la |votre )?carte|cvv)"
_VERBES_DEMANDE = r"(?:envoy|envoi|communiqu|transmet|donn|renvoy|saisi|r[ée]pond|indiqu|partag|dict|entr)"
_REGEX_DEMANDE = re.compile(
    rf"{_VERBES_DEMANDE}\w*(?:\W+\w+){{0,7}}?\W+{_SECRETS}\b", re.IGNORECASE
)
# Phrases de prévention écrites par les vraies banques : « ne le communiquez à personne »
_REGEX_PREVENTION = re.compile(
    r"(ne (?:le |la |les )?(?:communiquez|donnez|partagez|transmettez)|à personne|jamais)",
    re.IGNORECASE,
)


def extraire_liens(texte: str) -> list[str]:
    liens = []
    for lien in _REGEX_LIEN.findall(texte):
        liens.append(lien.rstrip(".,;:!?)\"'"))
    return liens


def domaine_de(lien: str) -> str:
    if not lien.lower().startswith("http"):
        lien = "http://" + lien
    return (urlparse(lien).hostname or "").lower().removeprefix("www.")


def est_officiel(domaine: str) -> bool:
    return any(domaine == d or domaine.endswith("." + d) for d in DOMAINES_OFFICIELS)


def cite_une_marque(texte: str) -> bool:
    t = texte.lower()
    return any(re.search(rf"\b{re.escape(m)}\b", t) for m in MARQUES)


def demande_code_secret(texte: str) -> bool:
    if _REGEX_PREVENTION.search(texte):
        return False
    return bool(_REGEX_DEMANDE.search(texte))


def appliquer_regles(texte: str, sortie: SortieModele) -> tuple[Categorie, int, Optional[str]]:
    """Renvoie (catégorie, risque, nom de la règle appliquée ou None)."""
    categorie, risque = sortie.categorie, sortie.risque

    if demande_code_secret(texte):
        if categorie in (Categorie.LEGITIME, Categorie.HORS_SUJET):
            categorie = Categorie.PHISHING_BANCAIRE
        return categorie, max(risque, 95), "R1_demande_de_code"

    liens_suspects = [l for l in extraire_liens(texte) if not est_officiel(domaine_de(l))]
    if liens_suspects and cite_une_marque(texte):
        if categorie in (Categorie.LEGITIME, Categorie.HORS_SUJET):
            categorie = Categorie.PHISHING_BANCAIRE
        return categorie, max(risque, 90), "R2_lien_imitation"

    return categorie, risque, None


def decider(categorie: Categorie, confiance: float, regle: Optional[str], seuil: float) -> Decision:
    """L'ordre compte : la règle métier passe AVANT la confiance du modèle."""
    if regle is not None:
        return Decision.ARNAQUE
    if confiance < seuil:
        return Decision.REVUE_HUMAINE      # « je ne sais pas »
    if categorie == Categorie.HORS_SUJET:
        return Decision.REFUS              # ce n'est pas un SMS
    if categorie == Categorie.LEGITIME:
        return Decision.FIABLE
    return Decision.ARNAQUE
