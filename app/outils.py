"""Les outils de l'agent, décrits en JSON Schema (format « function calling »).

Outils de LECTURE  : analyser_sms, verifier_lien, verifier_numero, consulter_guide
Outil d'ÉCRITURE   : signaler_numero  -> seulement si l'utilisateur l'a demandé.
"""
import json
import re

from .config import DOSSIER_DATA
from .regles import DOMAINES_MALVEILLANTS, MARQUES, RACCOURCISSEURS, domaine_de, est_officiel

OUTILS_ECRITURE = {"signaler_numero"}

OUTILS = [
    {
        "type": "function",
        "function": {
            "name": "analyser_sms",
            "description": "Analyse le texte d'un SMS reçu et dit s'il s'agit d'une arnaque (catégorie, risque, décision).",
            "parameters": {
                "type": "object",
                "properties": {"texte": {"type": "string", "description": "Le texte exact du SMS reçu"}},
                "required": ["texte"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verifier_lien",
            "description": "Vérifie si un lien (nom de domaine) est un site officiel, un site malveillant connu ou une imitation.",
            "parameters": {
                "type": "object",
                "properties": {"lien": {"type": "string", "description": "Le lien ou le nom de domaine, ex : poste-tn-colis.com"}},
                "required": ["lien"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verifier_numero",
            "description": "Vérifie si un numéro de téléphone a déjà été signalé comme frauduleux.",
            "parameters": {
                "type": "object",
                "properties": {"numero": {"type": "string", "description": "Numéro de téléphone, ex : +216 29 999 111"}},
                "required": ["numero"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consulter_guide",
            "description": "Cherche la réponse dans les guides de prévention contre les arnaques et cite la source.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "La question de l'utilisateur"}},
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "signaler_numero",
            "description": "Ajoute un numéro à la liste des numéros frauduleux. ACTION D'ÉCRITURE : à utiliser "
                           "UNIQUEMENT si l'utilisateur demande explicitement de signaler le numéro.",
            "parameters": {
                "type": "object",
                "properties": {
                    "numero": {"type": "string", "description": "Numéro à signaler"},
                    "motif": {"type": "string", "description": "Type d'arnaque, ex : usurpation_proche"},
                },
                "required": ["numero", "motif"],
                "additionalProperties": False,
            },
        },
    },
]

with open(DOSSIER_DATA / "numeros_signales.json", encoding="utf-8") as f:
    NUMEROS_SIGNALES: dict[str, str] = json.load(f)

SIGNALEMENTS: list[dict] = []  # signalements faits pendant la session (en mémoire)


def normaliser_numero(numero: str) -> str:
    chiffres = re.sub(r"\D", "", numero)
    if chiffres.startswith("00216"):
        chiffres = chiffres[5:]
    elif chiffres.startswith("216") and len(chiffres) == 11:
        chiffres = chiffres[3:]
    return "+216" + chiffres if len(chiffres) == 8 else "+" + chiffres


# ------------------------------ implémentations ------------------------------
def verifier_lien(lien: str) -> dict:
    domaine = domaine_de(lien)
    if not domaine:
        return {"lien": lien, "statut": "invalide", "conseil": "Ce n'est pas un lien valide."}
    if est_officiel(domaine):
        statut, conseil = "officiel", "Domaine officiel connu. Vérifiez quand même l'orthographe exacte."
    elif domaine in DOMAINES_MALVEILLANTS:
        statut, conseil = "malveillant_connu", "Site frauduleux déjà signalé. Ne cliquez pas."
    elif domaine in RACCOURCISSEURS:
        statut, conseil = "raccourci", "Lien raccourci : la vraie destination est cachée. Ne cliquez pas."
    elif any(m.replace(" ", "") in domaine for m in MARQUES):
        statut, conseil = "imitation_probable", "Le domaine reprend le nom d'une marque mais n'est pas officiel."
    else:
        statut, conseil = "inconnu", "Domaine inconnu : prudence."
    return {"lien": lien, "domaine": domaine, "statut": statut, "conseil": conseil}


def verifier_numero(numero: str) -> dict:
    n = normaliser_numero(numero)
    signale_session = [s for s in SIGNALEMENTS if s["numero"] == n]
    if n in NUMEROS_SIGNALES:
        return {"numero": n, "signale": True, "motif": NUMEROS_SIGNALES[n]}
    if signale_session:
        return {"numero": n, "signale": True, "motif": signale_session[-1]["motif"]}
    return {"numero": n, "signale": False, "motif": None}


def signaler_numero(numero: str, motif: str) -> dict:
    n = normaliser_numero(numero)
    SIGNALEMENTS.append({"numero": n, "motif": motif})
    return {"numero": n, "signale": True, "message": f"Le numéro {n} a été ajouté aux numéros suspects ({motif})."}
