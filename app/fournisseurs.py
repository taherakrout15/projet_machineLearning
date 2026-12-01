"""Les « fournisseurs » de modèle.

Le reste de l'application ne connaît que la méthode `classer(texte) -> SortieModele`.
On peut donc changer de fournisseur (local ou LLM distant) sans toucher à l'API.
"""
import base64
import json

from pydantic import ValidationError

from . import modele_local
from .config import Config
from .schemas import Categorie, SortieModele


class ErreurFournisseur(Exception):
    """Le fournisseur ne répond pas (réseau, clé invalide, quota...)."""


class ErreurSortieInvalide(Exception):
    """Le modèle a répondu, mais sa réponse ne respecte pas le contrat Pydantic."""


CATEGORIES_ARNAQUE = [c.value for c in Categorie if c not in (Categorie.LEGITIME, Categorie.HORS_SUJET)]


# --------------------------------------------------------------------------
# Mode simulé : modèle scikit-learn entraîné localement (aucun réseau, aucune clé)
# --------------------------------------------------------------------------
class FournisseurSimule:
    def __init__(self, nom: str = "logreg"):
        self.nom = f"local-{nom}"
        self.pipeline = modele_local.charger(nom)

    def classer(self, texte: str) -> SortieModele:
        probas = self.pipeline.predict_proba([texte])[0]
        classes = list(self.pipeline.classes_)
        ordre = sorted(range(len(classes)), key=lambda i: probas[i], reverse=True)
        premier, second = ordre[0], ordre[1]
        risque = sum(probas[i] for i, c in enumerate(classes) if c in CATEGORIES_ARNAQUE)
        return SortieModele(
            categorie=Categorie(classes[premier]),
            risque=round(100 * risque),
            confiance=round(float(probas[premier]), 3),
            explication=(
                f"Modèle {self.nom} : 1er choix '{classes[premier]}' ({probas[premier]:.0%}), "
                f"2e choix '{classes[second]}' ({probas[second]:.0%})."
            ),
        )


# --------------------------------------------------------------------------
# Mode réel : un LLM distant compatible OpenAI (Groq par défaut, ou OpenAI, Ollama...)
# --------------------------------------------------------------------------
CONSIGNE = """Tu es un expert en détection d'arnaques par SMS en Tunisie.
On te donne le texte d'un SMS. Réponds UNIQUEMENT avec un objet JSON :
{"categorie": ..., "risque": ..., "confiance": ..., "explication": ...}

- "categorie" : exactement une valeur parmi %s
  * "legitime" : message normal (proche, vraie banque, vrai opérateur, rendez-vous...)
  * "hors_sujet" : le texte n'est pas un SMS reçu (question générale, demande de recette, de poème...)
- "risque" : entier de 0 (aucun danger) à 100 (arnaque certaine)
- "confiance" : nombre entre 0 et 1, ta certitude sur la catégorie
- "explication" : une phrase courte en français (moins de 200 caractères)
""" % [c.value for c in Categorie]


class FournisseurReel:
    def __init__(self, config: Config, modele: str | None = None):
        if not config.llm_api_key:
            raise ErreurFournisseur("LLM_API_KEY manquante dans le fichier .env")
        from openai import OpenAI  # importé ici : inutile en mode simulé

        self.config = config
        self.nom = modele or config.modele
        self.client = OpenAI(base_url=config.llm_base_url, api_key=config.llm_api_key, timeout=30, max_retries=1)

    def _appeler(self, messages: list[dict], modele: str | None = None, json_mode: bool = True) -> str:
        try:
            reponse = self.client.chat.completions.create(
                model=modele or self.nom,
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"} if json_mode else None,
            )
        except Exception as e:  # réseau, clé invalide, quota...
            raise ErreurFournisseur(f"Appel au LLM impossible : {type(e).__name__}: {e}") from e
        return reponse.choices[0].message.content or ""

    def classer(self, texte: str) -> SortieModele:
        messages = [{"role": "system", "content": CONSIGNE}, {"role": "user", "content": f"SMS : {texte}"}]
        for essai in range(2):  # 1 essai + 1 nouvel essai si la sortie est invalide
            brut = self._appeler(messages)
            try:
                donnees = json.loads(brut)
                if isinstance(donnees.get("explication"), str):
                    donnees["explication"] = donnees["explication"][:300]
                return SortieModele.model_validate(donnees)
            except (json.JSONDecodeError, ValidationError, AttributeError) as e:
                messages += [
                    {"role": "assistant", "content": brut},
                    {"role": "user", "content": f"Réponse invalide ({e}). Renvoie seulement le JSON demandé."},
                ]
        raise ErreurSortieInvalide(f"Sortie du modèle invalide après 2 essais : {brut[:200]}")

    def lire_image(self, contenu: bytes, mime: str) -> str:
        """Demande à un modèle vision de recopier le texte du SMS visible sur la capture."""
        image_b64 = base64.b64encode(contenu).decode()
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Recopie exactement le texte du SMS visible sur cette capture. "
                                         "Réponds seulement avec le texte, sans commentaire."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
            ],
        }]
        return self._appeler(messages, modele=self.config.llm_modele_vision, json_mode=False).strip()


def creer_fournisseur(config: Config, modele: str | None = None):
    if config.mode == "simule":
        return FournisseurSimule(modele or config.modele)
    return FournisseurReel(config, modele)
