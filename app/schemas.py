"""Contrats Pydantic de l'API.

Ces contrats sont INDÉPENDANTS du fournisseur : que la réponse vienne du modèle
local scikit-learn ou d'un LLM distant, elle doit respecter exactement ces formats.
"""
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class Categorie(str, Enum):
    """Valeurs permises (énumération) : le modèle ne peut rien inventer d'autre."""
    LEGITIME = "legitime"
    PHISHING_BANCAIRE = "phishing_bancaire"
    FAUX_COLIS = "faux_colis"
    FAUSSE_LOTERIE = "fausse_loterie"
    ARNAQUE_EMPLOI = "arnaque_emploi"
    USURPATION_PROCHE = "usurpation_proche"
    HORS_SUJET = "hors_sujet"


class Decision(str, Enum):
    FIABLE = "fiable"                # message normal
    ARNAQUE = "arnaque"              # message dangereux
    REVUE_HUMAINE = "revue_humaine"  # le système n'est pas assez sûr : « je ne sais pas »
    REFUS = "refus"                  # ce n'est pas un SMS : on refuse de répondre


# ---------- Ce que le modèle doit renvoyer (validé avant d'être utilisé) ----------
class SortieModele(BaseModel):
    categorie: Categorie
    risque: int = Field(ge=0, le=100, description="Score de risque entre 0 et 100")
    confiance: float = Field(ge=0.0, le=1.0, description="Confiance entre 0 et 1")
    explication: str = Field(max_length=300)


# ---------- Entrées / sorties de l'API ----------
class DemandeAnalyse(BaseModel):
    texte: str = Field(min_length=5, max_length=1000, description="Le texte du SMS reçu")


class ReponseAnalyse(BaseModel):
    categorie: Categorie
    risque: int = Field(ge=0, le=100)
    confiance: float = Field(ge=0.0, le=1.0)
    decision: Decision
    explication: str
    regle_appliquee: Optional[str] = None
    modele: str
    seuil: float


class ReponseCapture(BaseModel):
    format_image: str
    largeur: int
    hauteur: int
    texte_lu: Optional[str] = None
    analyse: Optional[ReponseAnalyse] = None
    message: str


class DemandeGuide(BaseModel):
    question: str = Field(min_length=5, max_length=500)


class Source(BaseModel):
    document: str
    extrait: str
    score: float


class ReponseGuide(BaseModel):
    reponse: str
    sources: list[Source]
    je_ne_sais_pas: bool


class DemandeAgent(BaseModel):
    message: str = Field(min_length=3, max_length=2000)


class EtapeAgent(BaseModel):
    tour: int
    outil: str
    arguments: dict[str, Any]
    resultat: Any


class ReponseAgent(BaseModel):
    reponse: str
    etapes: list[EtapeAgent]
    tours: int
    arrete_par_limite: bool
