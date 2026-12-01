"""Configuration lue depuis le fichier .env (jamais de clé écrite dans le code)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_MODELES = RACINE / "modeles"
DOSSIER_RESULTATS = RACINE / "resultats"

load_dotenv(RACINE / ".env")


@dataclass
class Config:
    mode: str              # "simule" (modèle local, sans réseau) ou "reel" (LLM distant)
    modele: str            # nom du modèle utilisé
    seuil: float           # en dessous de ce seuil de confiance -> revue humaine
    max_tours: int         # nombre maximum de tours de l'agent
    llm_base_url: str
    llm_api_key: str
    llm_modele_vision: str
    taille_max_image: int  # en octets


def lire_config() -> Config:
    mode = os.getenv("MODE", "simule").strip().lower()
    if mode not in ("simule", "reel"):
        raise ValueError("MODE doit valoir 'simule' ou 'reel'")
    modele = os.getenv("MODELE", "")
    if mode == "simule" and modele not in ("logreg", "nb"):
        modele = "logreg"
    if mode == "reel" and modele in ("", "logreg", "nb"):
        modele = "openai/gpt-oss-20b"  # modèle LLM par défaut si MODELE n'est pas adapté
    return Config(
        mode=mode,
        modele=modele,
        seuil=float(os.getenv("SEUIL", "0.40")),
        max_tours=int(os.getenv("MAX_TOURS", "5")),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_modele_vision=os.getenv("LLM_MODELE_VISION", "meta-llama/llama-4-scout-17b-16e-instruct"),
        taille_max_image=int(os.getenv("TAILLE_MAX_IMAGE", str(2 * 1024 * 1024))),
    )
