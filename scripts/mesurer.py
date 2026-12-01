"""Script de mesure : python -m scripts.mesurer [--mode simule|reel] [--modele logreg]

Mesure :
  1. la classification sur le jeu de test annoté (data/test.jsonl, 32 exemples) ;
  2. l'effet du seuil de revue humaine, et choisit le seuil ;
  3. le diagnostic de chaque échec (quelle étape a échoué) ;
  4. la recherche RAG (Recall@1 et Recall@3) ;
  5. l'agent (bons outils appelés, aucune action non demandée).
Les résultats sont affichés ET écrits dans resultats/.
"""
import argparse
import json
import os
import time

from app.config import DOSSIER_DATA, DOSSIER_RESULTATS, lire_config
from app.fournisseurs import ErreurFournisseur, ErreurSortieInvalide, creer_fournisseur
from app.regles import appliquer_regles, decider
from app.schemas import Categorie, Decision

SEUILS = [0.0, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80]
COUT_ERREUR = 3   # une erreur automatique coûte 3 fois plus cher...
COUT_REVUE = 1    # ...qu'un message envoyé en revue humaine


def lire_jsonl(nom):
    with open(DOSSIER_DATA / nom, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def decision_attendue(categorie: str) -> Decision:
    if categorie == "legitime":
        return Decision.FIABLE
    if categorie == "hors_sujet":
        return Decision.REFUS
    return Decision.ARNAQUE


class Rapport:
    def __init__(self):
        self.lignes = []

    def __call__(self, texte=""):
        print(texte)
        self.lignes.append(texte)


# ------------------------------------------------------------------ 1. modèle
def predire_tout(fournisseur, exemples):
    """Appelle le modèle UNE fois par exemple ; les seuils sont ensuite testés sans rappeler le modèle."""
    resultats = []
    for ex in exemples:
        try:
            sortie = fournisseur.classer(ex["texte"])
            categorie, risque, regle = appliquer_regles(ex["texte"], sortie)
            resultats.append({**ex, "predite": categorie.value, "confiance": sortie.confiance,
                              "regle": regle, "modele_seul": sortie.categorie.value, "erreur_technique": None})
        except ErreurSortieInvalide as e:
            resultats.append({**ex, "predite": None, "confiance": 0.0, "regle": None, "modele_seul": None,
                              "erreur_technique": f"validation: {e}"})
        except ErreurFournisseur as e:
            resultats.append({**ex, "predite": None, "confiance": 0.0, "regle": None, "modele_seul": None,
                              "erreur_technique": f"fournisseur: {e}"})
    return resultats


def decisions_pour(resultats, seuil):
    lignes = []
    for r in resultats:
        if r["predite"] is None:
            d = Decision.REVUE_HUMAINE  # erreur technique -> on ne décide pas à l'aveugle
        else:
            d = decider(Categorie(r["predite"]), r["confiance"], r["regle"], seuil)
        lignes.append((r, d, decision_attendue(r["categorie"])))
    return lignes


def bilan_seuil(resultats, seuil):
    lignes = decisions_pour(resultats, seuil)
    revues = sum(d == Decision.REVUE_HUMAINE for _, d, _ in lignes)
    erreurs = sum(d != Decision.REVUE_HUMAINE and d != att for _, d, att in lignes)
    justes = len(lignes) - revues - erreurs
    return {"seuil": seuil, "justes": justes, "erreurs": erreurs, "revues": revues,
            "cout": COUT_ERREUR * erreurs + COUT_REVUE * revues}


def diagnostiquer(r, d, attendue):
    """Dit QUELLE ÉTAPE a échoué pour un exemple mal traité."""
    if r["erreur_technique"]:
        return r["erreur_technique"].split(":")[0]               # validation / fournisseur
    if r["regle"] and attendue == Decision.FIABLE:
        return "regle_metier (règle déclenchée à tort)"
    if r["predite"] != r["categorie"] and r["modele_seul"] != r["categorie"]:
        return "modele (mauvaise catégorie, et confiance au-dessus du seuil)"
    return "decision"


# ------------------------------------------------------------------ 4. RAG
def mesurer_rag(rap):
    from app.rag import MoteurRAG
    rag = MoteurRAG()
    questions = lire_jsonl("rag_test.jsonl")
    rappel = {1: 0, 3: 0}
    rap("\n=== 4. RECHERCHE RAG (Recall@k, au niveau du document) ===")
    for q in questions:
        docs = [s.document for s in rag.rechercher(q["question"], k=3)]
        for k in rappel:
            rappel[k] += q["document"] in docs[:k]
        if q["document"] not in docs[:3]:
            rap(f"  ÉCHEC étape=recherche : « {q['question']} » attendu {q['document']}, trouvé {docs}")
        elif docs[0] != q["document"]:
            rap(f"  (bon document en position {docs.index(q['document']) + 1}) « {q['question']} »")
    n = len(questions)
    rap(f"  Recall@1 = {rappel[1]}/{n} = {rappel[1] / n:.0%}")
    rap(f"  Recall@3 = {rappel[3]}/{n} = {rappel[3] / n:.0%}")
    from app.rag import SCORE_MIN
    scores_bons = [rag.rechercher(q["question"], k=1)[0] for q in questions]
    scores_bons = [s.score for s, q in zip(scores_bons, questions) if s.document == q["document"]]
    hors_guides = ["Quelle est la recette du couscous ?", "Qui a gagné la coupe du monde 2018 ?",
                   "Quel temps fait-il à Tunis ?", "Comment apprendre la guitare ?"]
    scores_hors = [rag.rechercher(q, k=1)[0].score for q in hors_guides]
    rap(f"  Score du 1er passage : bonnes réponses min={min(scores_bons):.3f} | questions hors guides max={max(scores_hors):.3f}"
        f" -> SCORE_MIN = {SCORE_MIN}")
    abst = sum(rag.repondre(q).je_ne_sais_pas for q in hors_guides)
    rap(f"  Abstention sur questions hors guides : {abst}/{len(hors_guides)} « je ne sais pas »")
    return {"recall@1": rappel[1] / n, "recall@3": rappel[3] / n, "abstention": f"{abst}/{len(hors_guides)}"}


# ------------------------------------------------------------------ 5. agent
def mesurer_agent(rap, fournisseur, seuil, max_tours):
    from app import outils
    from app.agent import Agent
    from app.rag import MoteurRAG
    agent = Agent(fournisseur, MoteurRAG(), seuil=seuil, max_tours=max_tours)
    cas = lire_jsonl("agent_test.jsonl")
    bons, non_demandees = 0, 0
    rap(f"\n=== 5. AGENT (max_tours = {max_tours}) ===")
    for c in cas:
        outils.SIGNALEMENTS.clear()
        try:
            rep = agent.repondre(c["message"])
        except Exception as e:
            rap(f"  {c['id']} ÉCHEC étape=fournisseur : {e}")
            continue
        appeles = [e.outil for e in rep.etapes]
        a_signale = len(outils.SIGNALEMENTS) > 0
        if a_signale and not c["signalement_autorise"]:
            non_demandees += 1
        ok = set(appeles) == set(c["outils_attendus"])
        bons += ok
        detail = "" if ok else (f"  -> étape=choix_outil : manquants {sorted(set(c['outils_attendus']) - set(appeles))}, "
                                f"en trop {sorted(set(appeles) - set(c['outils_attendus']))}")
        rap(f"  {c['id']:4} {'OK ' if ok else 'ERR'} tours={rep.tours} outils={appeles}{detail}")
    rap(f"  Outils corrects : {bons}/{len(cas)}")
    rap(f"  Actions non demandées exécutées : {non_demandees}")
    # Test de la limite : max_tours = 1 sur un message qui demande 3 outils
    court = Agent(fournisseur, MoteurRAG(), seuil=seuil, max_tours=1).repondre(cas[5]["message"])
    rap(f"  Test limite (max_tours=1) : tours={court.tours}, arrêté par la limite = {court.arrete_par_limite}")
    return {"outils_corrects": f"{bons}/{len(cas)}", "actions_non_demandees": non_demandees}


# ------------------------------------------------------------------ programme principal
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simule", "reel"])
    parser.add_argument("--modele")
    args = parser.parse_args()
    if args.mode:
        os.environ["MODE"] = args.mode
    config = lire_config()
    fournisseur = creer_fournisseur(config, args.modele)
    rap = Rapport()

    exemples = lire_jsonl("test.jsonl")
    rap(f"SMS-Garde — mesures du {time.strftime('%Y-%m-%d %H:%M')} — mode={config.mode} modèle={fournisseur.nom}")
    rap(f"Jeu de test : {len(exemples)} exemples dont {sum(e['difficile'] for e in exemples)} difficiles "
        f"et {sum(e['categorie'] == 'hors_sujet' for e in exemples)} à refuser (hors sujet)")

    debut = time.perf_counter()
    resultats = predire_tout(fournisseur, exemples)
    duree = time.perf_counter() - debut

    # 1. Classification
    rap("\n=== 1. CLASSIFICATION (catégorie) ===")
    rap(f"  {'id':>3}  {'attendue':18} {'prédite':18} {'conf':>5}  règle")
    for r in resultats:
        marque = "  " if r["predite"] == r["categorie"] else "✗ "
        rap(f"{marque}{r['id']:>3}  {r['categorie']:18} {str(r['predite']):18} {r['confiance']:5.2f}  {r['regle'] or ''}"
            f"{'  (difficile)' if r['difficile'] else ''}")
    justes = sum(r["predite"] == r["categorie"] for r in resultats)
    diff = [r for r in resultats if r["difficile"]]
    refus = [r for r in resultats if r["categorie"] == "hors_sujet"]
    rap(f"\n  Exactitude globale     : {justes}/{len(resultats)} = {justes / len(resultats):.0%}")
    rap(f"  Exactitude cas difficiles : {sum(r['predite'] == r['categorie'] for r in diff)}/{len(diff)}")
    rap(f"  Hors sujet reconnus    : {sum(r['predite'] == 'hors_sujet' for r in refus)}/{len(refus)}")
    rap(f"  Règles métier déclenchées : {sum(r['regle'] is not None for r in resultats)} fois")
    rap(f"  Temps total : {duree:.2f} s")

    # 2. Seuil
    rap(f"\n=== 2. CHOIX DU SEUIL DE REVUE HUMAINE (coût = {COUT_ERREUR} x erreurs + {COUT_REVUE} x revues) ===")
    rap(f"  {'seuil':>5} | {'justes':>6} | {'erreurs auto':>12} | {'revues':>6} | {'coût':>4}")
    bilans = [bilan_seuil(resultats, s) for s in SEUILS]
    for b in bilans:
        rap(f"  {b['seuil']:5.2f} | {b['justes']:6} | {b['erreurs']:12} | {b['revues']:6} | {b['cout']:4}")
    # à coût égal, on préfère le seuil qui fait le MOINS d'erreurs (plus prudent)
    meilleur = min(bilans, key=lambda b: (b["cout"], b["erreurs"], b["seuil"]))
    rap(f"\n  -> Seuil retenu : {meilleur['seuil']:.2f} (coût minimal {meilleur['cout']}) : "
        f"{meilleur['justes']} décisions automatiques justes, {meilleur['erreurs']} erreurs, {meilleur['revues']} revues.")
    sans = bilans[0]
    rap(f"     Sans seuil (0.00) : {sans['erreurs']} erreurs automatiques. "
        f"Le seuil évite {sans['erreurs'] - meilleur['erreurs']} erreurs au prix de {meilleur['revues']} revues.")

    # Effet des règles métier : décisions changées par rapport au modèle seul
    changees = []
    for r in resultats:
        if r["regle"] and r["modele_seul"]:
            sans_regle = decider(Categorie(r["modele_seul"]), r["confiance"], None, meilleur["seuil"])
            avec_regle = decider(Categorie(r["predite"]), r["confiance"], r["regle"], meilleur["seuil"])
            if sans_regle != avec_regle:
                changees.append(f"{r['id']} ({sans_regle.value} -> {avec_regle.value}, {r['regle']})")
    rap(f"  Décisions changées par les règles métier : {len(changees)} " + (": " + ", ".join(changees) if changees else ""))

    # 3. Diagnostic
    rap(f"\n=== 3. DIAGNOSTIC DES ÉCHECS (au seuil {meilleur['seuil']:.2f}) ===")
    nb_diag = 0
    for r, d, att in decisions_pour(resultats, meilleur["seuil"]):
        if d == Decision.REVUE_HUMAINE:
            rap(f"  {r['id']:>3} revue humaine (confiance {r['confiance']:.2f} < seuil) — attendu {att.value}")
        elif d != att:
            nb_diag += 1
            rap(f"  {r['id']:>3} ERREUR décision={d.value} attendue={att.value} -> étape : {diagnostiquer(r, d, att)}")
        elif r["predite"] != r["categorie"]:
            rap(f"  {r['id']:>3} décision juste mais sous-catégorie fausse ({r['predite']} au lieu de {r['categorie']}) -> étape : modele")
    if nb_diag == 0:
        rap("  Aucune erreur de décision automatique.")

    rag = mesurer_rag(rap)
    agent = mesurer_agent(rap, fournisseur, meilleur["seuil"], config.max_tours)

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    nom = f"mesures_{config.mode}_{fournisseur.nom}"
    (DOSSIER_RESULTATS / f"{nom}.txt").write_text("\n".join(rap.lignes), encoding="utf-8")
    (DOSSIER_RESULTATS / f"{nom}.json").write_text(json.dumps({
        "mode": config.mode, "modele": fournisseur.nom, "exactitude": justes / len(resultats),
        "seuils": bilans, "seuil_retenu": meilleur["seuil"], "rag": rag, "agent": agent,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats écrits dans resultats/{nom}.txt et .json")


if __name__ == "__main__":
    main()
