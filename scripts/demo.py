"""Démonstration pour la soutenance : python -m scripts.demo

Montre : 1 cas réussi, 1 cas envoyé en revue humaine, 1 cas refusé,
1 règle métier, 1 erreur gérée, l'agent et le RAG.
"""
import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def montrer(titre, reponse):
    print(f"\n### {titre}  ->  HTTP {reponse.status_code}")
    print(json.dumps(reponse.json(), indent=2, ensure_ascii=False)[:1200])


montrer("1. Cas réussi (arnaque détectée)",
        client.post("/analyser", json={"texte": "Maman c'est moi, nouveau numéro, envoie-moi 150 DT par D17 je t'explique plus tard."}))
montrer("2. Cas envoyé en revue humaine (le modèle hésite)",
        client.post("/analyser", json={"texte": "Félicitations pour ton diplôme !! On fête ça ce soir ?"}))
montrer("3. Cas refusé (ce n'est pas un SMS)",
        client.post("/analyser", json={"texte": "Quelle est la population de la Tunisie ?"}))
montrer("4. Règle métier qui décide à la place du modèle",
        client.post("/analyser", json={"texte": "Bonjour, ici le service client de votre banque, merci de nous transmettre le code reçu pour annuler l'opération."}))
montrer("5. Erreur gérée (texte trop court -> 422)",
        client.post("/analyser", json={"texte": "ok"}))
montrer("6. Erreur gérée (faux PNG -> 415)",
        client.post("/analyser-capture", files={"fichier": ("faux.png", b"pas une image", "image/png")}))
montrer("7. Agent (sans demande de signalement : aucun signalement)",
        client.post("/agent", json={"message": "J'ai reçu : \"Vous avez gagné un iPhone, réclamez-le sur ooredoo-cadeau.com\" du +216 50 111 222. C'est vrai ?"}))
montrer("8. RAG avec source",
        client.post("/guide", json={"question": "Que faire si j'ai donné mon numéro de carte ?"}))
