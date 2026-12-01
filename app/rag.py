"""RAG : répondre à partir des guides de prévention (dossier data/guides).

1. Découpage : chaque guide est découpé en paragraphes (= passages).
2. Recherche : TF-IDF + similarité cosinus entre la question et chaque passage.
3. Réponse  : on répond avec les meilleurs passages en CITANT le document source.
   Si le meilleur score est trop faible, on répond « je ne sais pas ».
"""
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DOSSIER_DATA
from .schemas import ReponseGuide, Source

# En dessous de ce score, aucun passage n'est pertinent -> « je ne sais pas ».
# Choisi avec scripts/mesurer.py : les bonnes réponses ont un score >= 0.20,
# les questions hors guides (football...) montent jusqu'à 0.17.
SCORE_MIN = 0.18

MOTS_VIDES = """le la les un une des de du d l au aux et ou en à a est ce cet cette ces
que qui quoi dont il elle on je tu nous vous ils elles mon ma mes ton ta tes son sa ses
pour par sur dans avec sans ne pas plus se s y me m te t lui leur leurs c qu j n si
être avoir fait faire dois peux peut comment quand""".split()


@dataclass
class Passage:
    document: str
    titre: str
    texte: str


def _normaliser(texte: str) -> str:
    return re.sub(r"[’']", " ", texte.lower())


class MoteurRAG:
    def __init__(self, dossier=DOSSIER_DATA / "guides"):
        self.passages: list[Passage] = []
        for fichier in sorted(dossier.glob("*.md")):
            lignes = fichier.read_text(encoding="utf-8").strip().split("\n")
            titre = lignes[0].lstrip("# ").strip()
            for paragraphe in "\n".join(lignes[1:]).split("\n\n"):
                if paragraphe.strip():
                    # on ajoute le titre au passage : il aide beaucoup la recherche
                    self.passages.append(Passage(fichier.name, titre, paragraphe.strip()))
        self.vectoriseur = TfidfVectorizer(preprocessor=_normaliser, stop_words=MOTS_VIDES, ngram_range=(1, 2), sublinear_tf=True)
        self.matrice = self.vectoriseur.fit_transform([f"{p.titre} {p.texte}" for p in self.passages])

    def rechercher(self, question: str, k: int = 3) -> list[Source]:
        scores = cosine_similarity(self.vectoriseur.transform([question]), self.matrice)[0]
        meilleurs = scores.argsort()[::-1][:k]
        return [
            Source(document=self.passages[i].document, extrait=self.passages[i].texte, score=round(float(scores[i]), 3))
            for i in meilleurs
        ]

    def repondre(self, question: str, fournisseur_reel=None, k: int = 3) -> ReponseGuide:
        sources = self.rechercher(question, k)
        if not sources or sources[0].score < SCORE_MIN:
            return ReponseGuide(
                reponse="Je ne sais pas : aucun de mes guides ne parle de cette question.",
                sources=[], je_ne_sais_pas=True,
            )
        if fournisseur_reel is None:
            # Mode simulé : réponse extractive = le meilleur passage, avec sa source
            reponse = f"{sources[0].extrait} [source : {sources[0].document}]"
        else:
            contexte = "\n\n".join(f"[{s.document}] {s.extrait}" for s in sources)
            messages = [
                {"role": "system", "content": "Réponds en français, en 3 phrases maximum, UNIQUEMENT à partir des "
                 "extraits fournis. Cite la source entre crochets, par exemple [faux_colis.md]. "
                 "Si les extraits ne permettent pas de répondre, dis « Je ne sais pas »."},
                {"role": "user", "content": f"Extraits :\n{contexte}\n\nQuestion : {question}"},
            ]
            reponse = fournisseur_reel._appeler(messages, json_mode=False).strip()
        return ReponseGuide(reponse=reponse, sources=sources, je_ne_sais_pas=False)
