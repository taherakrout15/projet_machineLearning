"""Agent avec outils.

Garanties :
  - la boucle est limitée à `max_tours` tours ;
  - AUCUNE action d'écriture (signaler_numero) sans demande explicite de l'utilisateur.
    Le contrôle est fait par NOTRE code (fonction `action_autorisee`), pas par le modèle :
    même si le LLM essaie d'appeler l'outil, l'appel est bloqué.
"""
import json
import re

from . import outils
from .regles import extraire_liens
from .schemas import EtapeAgent, ReponseAgent
from .service import analyser

_REGEX_CITATION = re.compile(r"[\"«“]\s*(.+?)\s*[\"»”]", re.DOTALL)
_REGEX_NUMERO = re.compile(r"(?:\+|00)?216[\s.-]?\d{2}[\s.-]?\d{3}[\s.-]?\d{3}|\b\d{2}[\s.]\d{3}[\s.]\d{3}\b")
_REGEX_DEMANDE_SIGNALEMENT = re.compile(r"\bsignal(?:e|er|ez|es)\b", re.IGNORECASE)
_REGEX_QUESTION_GUIDE = re.compile(r"\b(que faire|quoi faire|comment|pourquoi|dois-je|conseil)\b", re.IGNORECASE)

CONSIGNE_AGENT = """Tu es un assistant anti-arnaque par SMS. Utilise les outils pour vérifier avant de répondre.
- N'appelle signaler_numero QUE si l'utilisateur demande explicitement de signaler un numéro.
- Réponds en français, en 3 phrases maximum, en citant ce que les outils ont trouvé."""


def paroles_utilisateur(message: str) -> str:
    """Le message SANS les SMS cités entre guillemets : un SMS cité n'est pas une demande de l'utilisateur."""
    return _REGEX_CITATION.sub(" ", message)


def action_autorisee(nom_outil: str, message: str) -> bool:
    if nom_outil in outils.OUTILS_ECRITURE:
        return bool(_REGEX_DEMANDE_SIGNALEMENT.search(paroles_utilisateur(message)))
    return True


class Agent:
    def __init__(self, fournisseur, rag, seuil: float, max_tours: int = 5):
        self.fournisseur = fournisseur
        self.rag = rag
        self.seuil = seuil
        self.max_tours = max_tours

    # ------------------------------------------------------------------ outils
    def executer_outil(self, nom: str, arguments: dict, message: str):
        if not action_autorisee(nom, message):
            return {"erreur": "Action refusée : l'utilisateur n'a pas demandé de signalement."}
        try:
            if nom == "analyser_sms":
                return analyser(arguments["texte"], self.fournisseur, self.seuil).model_dump(mode="json")
            if nom == "verifier_lien":
                return outils.verifier_lien(arguments["lien"])
            if nom == "verifier_numero":
                return outils.verifier_numero(arguments["numero"])
            if nom == "consulter_guide":
                sources = self.rag.rechercher(arguments["question"], k=2)
                return [s.model_dump() for s in sources]
            if nom == "signaler_numero":
                return outils.signaler_numero(arguments["numero"], arguments.get("motif", "non_precise"))
        except KeyError as e:
            return {"erreur": f"Argument manquant : {e}"}
        return {"erreur": f"Outil inconnu : {nom}"}

    def repondre(self, message: str) -> ReponseAgent:
        if getattr(self.fournisseur, "client", None) is not None:
            return self._boucle_llm(message)
        return self._boucle_simulee(message)

    # ------------------------------------------------- mode simulé (planificateur à règles)
    def _prochaine_action(self, message: str, faits: list[tuple[str, dict]]):
        """Choisit le prochain outil à appeler en fonction de ce qui a déjà été fait."""
        deja = [(n, json.dumps(a, sort_keys=True)) for n, a in faits]

        def pas_encore(nom, args):
            return (nom, json.dumps(args, sort_keys=True)) not in deja

        candidats = []
        for sms in _REGEX_CITATION.findall(message):
            candidats.append(("analyser_sms", {"texte": sms}))
        for lien in extraire_liens(message):
            candidats.append(("verifier_lien", {"lien": lien}))
        numeros = _REGEX_NUMERO.findall(message)
        for numero in numeros:
            candidats.append(("verifier_numero", {"numero": numero}))
        if numeros and action_autorisee("signaler_numero", message):
            motif = "non_precise"
            for nom, resultat in self._resultats:
                if nom == "analyser_sms" and isinstance(resultat, dict):
                    motif = resultat.get("categorie", motif)
            candidats.append(("signaler_numero", {"numero": numeros[0], "motif": motif}))
        if not candidats or _REGEX_QUESTION_GUIDE.search(paroles_utilisateur(message)):
            candidats.append(("consulter_guide", {"question": message}))

        for nom, args in candidats:
            if pas_encore(nom, args):
                return nom, args
        return None  # plus rien à faire

    def _boucle_simulee(self, message: str) -> ReponseAgent:
        etapes, faits, self._resultats = [], [], []
        for tour in range(1, self.max_tours + 1):
            action = self._prochaine_action(message, faits)
            if action is None:
                return ReponseAgent(reponse=self._rediger(etapes), etapes=etapes, tours=tour - 1, arrete_par_limite=False)
            nom, args = action
            resultat = self.executer_outil(nom, args, message)
            faits.append((nom, args))
            self._resultats.append((nom, resultat))
            etapes.append(EtapeAgent(tour=tour, outil=nom, arguments=args, resultat=resultat))
        fini = self._prochaine_action(message, faits) is None
        return ReponseAgent(reponse=self._rediger(etapes, limite=not fini), etapes=etapes,
                            tours=self.max_tours, arrete_par_limite=not fini)

    @staticmethod
    def _rediger(etapes: list[EtapeAgent], limite: bool = False) -> str:
        phrases = []
        for e in etapes:
            r = e.resultat
            if isinstance(r, dict) and "erreur" in r:
                phrases.append(r["erreur"])
            elif e.outil == "analyser_sms":
                phrases.append(f"Le SMS est classé « {r['categorie']} » (risque {r['risque']}/100, décision : {r['decision']}).")
            elif e.outil == "verifier_lien":
                phrases.append(f"Le lien {r.get('domaine', r['lien'])} est « {r['statut']} » : {r['conseil']}")
            elif e.outil == "verifier_numero":
                phrases.append(f"Le numéro {r['numero']} " + (f"est déjà signalé ({r['motif']})." if r["signale"] else "n'est pas dans la liste des numéros signalés."))
            elif e.outil == "consulter_guide" and r:
                phrases.append(f"D'après le guide : {r[0]['extrait']} [source : {r[0]['document']}]")
            elif e.outil == "signaler_numero":
                phrases.append(r["message"])
        if limite:
            phrases.append("(Limite de tours atteinte : l'analyse est incomplète.)")
        return " ".join(phrases) or "Je ne sais pas comment vous aider avec ce message."

    # ------------------------------------------------------- mode réel (LLM + function calling)
    def _boucle_llm(self, message: str) -> ReponseAgent:
        client, modele = self.fournisseur.client, self.fournisseur.nom
        messages = [{"role": "system", "content": CONSIGNE_AGENT}, {"role": "user", "content": message}]
        etapes = []
        for tour in range(1, self.max_tours + 1):
            reponse = client.chat.completions.create(model=modele, messages=messages, tools=outils.OUTILS,
                                                     tool_choice="auto", temperature=0)
            msg = reponse.choices[0].message
            if not msg.tool_calls:
                return ReponseAgent(reponse=msg.content or "", etapes=etapes, tours=tour, arrete_par_limite=False)
            messages.append(msg.model_dump(exclude_none=True))
            for appel in msg.tool_calls:
                try:
                    args = json.loads(appel.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                resultat = self.executer_outil(appel.function.name, args, message)
                etapes.append(EtapeAgent(tour=tour, outil=appel.function.name, arguments=args, resultat=resultat))
                messages.append({"role": "tool", "tool_call_id": appel.id,
                                 "content": json.dumps(resultat, ensure_ascii=False)})
        return ReponseAgent(reponse="Limite de tours atteinte avant une réponse finale.", etapes=etapes,
                            tours=self.max_tours, arrete_par_limite=True)
