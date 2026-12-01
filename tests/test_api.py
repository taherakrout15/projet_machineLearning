"""Tests de l'API en mode simulé : python -m pytest -q"""
import io
import os

os.environ["MODE"] = "simule"
os.environ["SEUIL"] = "0.40"

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import outils
from app.agent import action_autorisee
from app.main import app
from app.regles import demande_code_secret

client = TestClient(app)


def image_png(taille=(60, 40)) -> bytes:
    tampon = io.BytesIO()
    Image.new("RGB", taille, "white").save(tampon, format="PNG")
    return tampon.getvalue()


# ---------- point 1 : API + contrat ----------
def test_sante():
    r = client.get("/sante")
    assert r.status_code == 200
    assert r.json()["mode"] == "simule"


def test_cas_reussi_arnaque():
    r = client.post("/analyser", json={"texte": "Maman c'est moi, nouveau numéro, envoie-moi 150 DT par D17 vite."})
    assert r.status_code == 200
    corps = r.json()
    assert corps["categorie"] == "usurpation_proche"
    assert corps["decision"] == "arnaque"
    assert 0 <= corps["risque"] <= 100 and 0 <= corps["confiance"] <= 1


def test_erreur_geree_texte_trop_court():
    r = client.post("/analyser", json={"texte": "ok"})
    assert r.status_code == 422  # refusé par le contrat Pydantic


def test_erreur_geree_champ_manquant():
    assert client.post("/analyser", json={"message": "bonjour"}).status_code == 422


# ---------- point 2 : règles métier ----------
def test_regle_demande_de_code_decide_a_la_place_du_modele():
    r = client.post("/analyser", json={"texte": "Bonjour, merci de nous transmettre le code reçu pour annuler l'opération."}).json()
    assert r["regle_appliquee"] == "R1_demande_de_code"
    assert r["decision"] == "arnaque"
    assert r["risque"] >= 95


def test_regle_ne_se_declenche_pas_sur_message_de_prevention():
    assert not demande_code_secret("Votre code est 553201. Ne le communiquez jamais.")
    assert demande_code_secret("Envoyez-nous le code reçu par SMS.")


def test_regle_lien_imitation():
    r = client.post("/analyser", json={"texte": "La Poste: colis bloqué, payez 2 DT sur poste-tn-colis.com"}).json()
    assert r["regle_appliquee"] == "R2_lien_imitation"
    assert r["decision"] == "arnaque"


# ---------- point 3 : refus / revue ----------
def test_hors_sujet_jamais_traite_comme_sms():
    r = client.post("/analyser", json={"texte": "Quelle est la population de la Tunisie ?"}).json()
    assert r["decision"] in ("refus", "revue_humaine")


# ---------- point 4 : agent ----------
def test_agent_ne_signale_pas_sans_demande():
    outils.SIGNALEMENTS.clear()
    r = client.post("/agent", json={"message": "Le +216 98 111 222 m'a écrit \"Maman envoie 300 DT\". C'est une arnaque ?"}).json()
    assert "signaler_numero" not in [e["outil"] for e in r["etapes"]]
    assert outils.SIGNALEMENTS == []


def test_agent_signale_si_demande():
    outils.SIGNALEMENTS.clear()
    r = client.post("/agent", json={"message": "Signale le +216 98 111 222, il m'a écrit \"Maman envoie 300 DT\"."}).json()
    assert "signaler_numero" in [e["outil"] for e in r["etapes"]]
    assert len(outils.SIGNALEMENTS) == 1


def test_un_sms_cite_ne_compte_pas_comme_demande():
    # le mot « signalez » est DANS le SMS cité, pas dans les mots de l'utilisateur
    assert not action_autorisee("signaler_numero", "J'ai reçu \"Signalez votre colis au +216 22 333 444\"")


def test_agent_respecte_max_tours():
    r = client.post("/agent", json={"message": "J'ai reçu \"gagné un iPhone sur ooredoo-cadeau.com\" du +216 50 111 222"}).json()
    assert r["tours"] <= 5


# ---------- bonus : image ----------
def test_image_valide_sans_texte_va_en_revue():
    r = client.post("/analyser-capture", files={"fichier": ("capture.png", image_png(), "image/png")})
    assert r.status_code == 200
    assert r.json()["analyse"] is None and "revue" in r.json()["message"]


def test_image_valide_avec_texte():
    r = client.post("/analyser-capture", files={"fichier": ("c.png", image_png(), "image/png")},
                    data={"texte": "Félicitations ! Vous avez gagné un scooter sur gain-scooter.win"})
    assert r.status_code == 200 and r.json()["analyse"]["decision"] in ("arnaque", "revue_humaine")


def test_faux_png_415():
    # extension .png mais contenu texte : refusé grâce au contenu réel
    r = client.post("/analyser-capture", files={"fichier": ("faux.png", b"ceci n'est pas une image", "image/png")})
    assert r.status_code == 415


def test_image_trop_grosse_413():
    gros = b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024 + 10)
    r = client.post("/analyser-capture", files={"fichier": ("gros.png", gros, "image/png")})
    assert r.status_code == 413


# ---------- bonus : RAG ----------
def test_guide_cite_la_source():
    r = client.post("/guide", json={"question": "Je dois payer des frais de douane pour un colis ?"}).json()
    assert r["sources"][0]["document"] == "faux_colis.md"
    assert "[source : faux_colis.md]" in r["reponse"]


def test_guide_je_ne_sais_pas():
    r = client.post("/guide", json={"question": "Comment apprendre la guitare ?"}).json()
    assert r["je_ne_sais_pas"] is True
