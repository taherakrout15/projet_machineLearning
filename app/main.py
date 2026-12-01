"""API « SMS-Garde » : détection d'arnaques par SMS.

Lancement : uvicorn app.main:app --reload    puis ouvrir http://127.0.0.1:8000/docs
"""
from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .agent import Agent
from .config import lire_config
from .fournisseurs import ErreurFournisseur, ErreurSortieInvalide, FournisseurReel, creer_fournisseur
from .images import valider_image
from .rag import MoteurRAG
from .schemas import (DemandeAgent, DemandeAnalyse, DemandeGuide, Decision, ReponseAgent, ReponseAnalyse,
                      ReponseCapture, ReponseGuide)
from .service import analyser

app = FastAPI(title="SMS-Garde", description="Détection d'arnaques par SMS avec un modèle, des règles métier, un agent et du RAG.")


@lru_cache
def composants():
    """Créés une seule fois (au premier appel), puis réutilisés."""
    config = lire_config()
    fournisseur = creer_fournisseur(config)
    rag = MoteurRAG()
    agent = Agent(fournisseur, rag, seuil=config.seuil, max_tours=config.max_tours)
    return config, fournisseur, rag, agent


# --------------------------- erreurs gérées proprement ---------------------------
@app.exception_handler(ErreurFournisseur)
async def erreur_fournisseur(_: Request, exc: ErreurFournisseur):
    return JSONResponse(status_code=503, content={"erreur": "fournisseur_indisponible", "detail": str(exc)})


@app.exception_handler(ErreurSortieInvalide)
async def erreur_sortie(_: Request, exc: ErreurSortieInvalide):
    return JSONResponse(status_code=502, content={"erreur": "sortie_modele_invalide", "detail": str(exc)})


# ------------------------------------ routes ------------------------------------
@app.get("/sante")
def sante():
    config, fournisseur, _, _ = composants()
    return {"statut": "ok", "mode": config.mode, "modele": fournisseur.nom, "seuil": config.seuil, "max_tours": config.max_tours}


@app.post("/analyser", response_model=ReponseAnalyse)
def route_analyser(demande: DemandeAnalyse):
    config, fournisseur, _, _ = composants()
    return analyser(demande.texte, fournisseur, config.seuil)


@app.post("/analyser-capture", response_model=ReponseCapture)
async def route_capture(fichier: UploadFile = File(...), texte: Optional[str] = Form(None)):
    """Capture d'écran d'un SMS (PNG/JPEG, 2 Mo max). Le texte peut être fourni à la main."""
    config, fournisseur, _, _ = composants()
    contenu = await fichier.read(config.taille_max_image + 1)  # on ne lit pas plus que nécessaire
    fmt, mime, largeur, hauteur = valider_image(contenu, config.taille_max_image)

    texte_lu = texte
    if not texte_lu and isinstance(fournisseur, FournisseurReel):
        texte_lu = fournisseur.lire_image(contenu, mime)  # lecture par un modèle vision

    if not texte_lu or len(texte_lu.strip()) < 5:
        return ReponseCapture(format_image=fmt, largeur=largeur, hauteur=hauteur, texte_lu=None, analyse=None,
                              message="Image valide, mais texte illisible en mode simulé : envoyée en revue humaine "
                                      f"({Decision.REVUE_HUMAINE.value}). Ajoutez le champ 'texte'.")
    resultat = analyser(texte_lu.strip()[:1000], fournisseur, config.seuil)
    return ReponseCapture(format_image=fmt, largeur=largeur, hauteur=hauteur, texte_lu=texte_lu,
                          analyse=resultat, message="Capture analysée.")


@app.post("/guide", response_model=ReponseGuide)
def route_guide(demande: DemandeGuide):
    _, fournisseur, rag, _ = composants()
    reel = fournisseur if isinstance(fournisseur, FournisseurReel) else None
    return rag.repondre(demande.question, fournisseur_reel=reel)


@app.post("/agent", response_model=ReponseAgent)
def route_agent(demande: DemandeAgent):
    *_, agent = composants()
    try:
        return agent.repondre(demande.message)
    except (ErreurFournisseur, ErreurSortieInvalide):
        raise
    except Exception as e:  # erreur inattendue pendant la boucle de l'agent
        raise HTTPException(500, f"Erreur de l'agent : {type(e).__name__}")
