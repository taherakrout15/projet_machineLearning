"""Validation d'une capture d'écran par son CONTENU RÉEL (pas par son nom ni son extension).

  - trop gros                          -> 413 Payload Too Large
  - pas une vraie image PNG/JPEG       -> 415 Unsupported Media Type
"""
import io

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": ("png", "image/png"),
    b"\xff\xd8\xff": ("jpeg", "image/jpeg"),
}


def valider_image(contenu: bytes, taille_max: int) -> tuple[str, str, int, int]:
    """Renvoie (format, type mime, largeur, hauteur) ou lève une HTTPException."""
    if len(contenu) > taille_max:
        raise HTTPException(413, f"Image trop lourde : {len(contenu)} octets (maximum {taille_max}).")
    if len(contenu) == 0:
        raise HTTPException(415, "Fichier vide.")

    format_trouve = None
    for signature, (fmt, mime) in SIGNATURES.items():
        if contenu.startswith(signature):  # « nombres magiques » au début du fichier
            format_trouve = (fmt, mime)
    if format_trouve is None:
        raise HTTPException(415, "Seules les images PNG ou JPEG sont acceptées (contenu du fichier vérifié).")

    try:
        with Image.open(io.BytesIO(contenu)) as img:
            img.verify()  # vérifie que l'image n'est pas corrompue
        with Image.open(io.BytesIO(contenu)) as img:
            largeur, hauteur = img.size
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise HTTPException(415, "Le fichier commence comme une image mais il est corrompu.")
    return format_trouve[0], format_trouve[1], largeur, hauteur
