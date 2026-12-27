import cv2
import hashlib
import json

from config import (
    EPFL_VIDEOS,
    PENNFUDAN_DIR,
    METRICS_DIR
)


def calculer_sha256(chemin):

    sha256 = hashlib.sha256()

    with open(
        chemin,
        "rb"
    ) as fichier:

        for bloc in iter(
            lambda: fichier.read(4096),
            b""
        ):

            sha256.update(bloc)

    return sha256.hexdigest()


def auditer_video(chemin):

    resultat = {
        "fichier": chemin.name,
        "existe": chemin.exists()
    }

    if not chemin.exists():
        return resultat

    capture = cv2.VideoCapture(
        str(chemin)
    )

    resultat["lisible"] = (
        capture.isOpened()
    )

    if capture.isOpened():

        resultat["nombre_frames"] = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        resultat["fps"] = capture.get(
            cv2.CAP_PROP_FPS
        )

        resultat["largeur"] = int(
            capture.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        resultat["hauteur"] = int(
            capture.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

    capture.release()

    resultat["sha256"] = (
        calculer_sha256(chemin)
    )

    return resultat


def auditer_pennfudan():

    images_dir = (
        PENNFUDAN_DIR / "PNGImages"
    )

    masques_dir = (
        PENNFUDAN_DIR / "PedMasks"
    )

    images = (
        list(images_dir.glob("*.png"))
        if images_dir.exists()
        else []
    )

    masques = (
        list(masques_dir.glob("*.png"))
        if masques_dir.exists()
        else []
    )

    # Noms sans extension
    noms_images = {
        image.stem
        for image in images
    }

    # Suppression du suffixe _mask
    noms_masques = {
        masque.stem.removesuffix("_mask")
        for masque in masques
    }

    correspondances = (
        noms_images & noms_masques
    )

    images_sans_masque = (
        noms_images - noms_masques
    )

    masques_sans_image = (
        noms_masques - noms_images
    )

    # SHA-256 des images
    hash_images = {
        image.name: calculer_sha256(image)
        for image in images
    }

    # SHA-256 des masques
    hash_masques = {
        masque.name: calculer_sha256(masque)
        for masque in masques
    }

    resultat = {

        "images_presentes": images_dir.exists(),

        "masques_presents": masques_dir.exists(),

        "nombre_images": len(images),

        "nombre_masques": len(masques),

        "nombre_correspondances": len(
            correspondances
        ),

        "images_sans_masque": sorted(
            images_sans_masque
        ),

        "masques_sans_image": sorted(
            masques_sans_image
        ),

        "sha256_images": hash_images,

        "sha256_masques": hash_masques
    }

    return resultat


def lancer_audit():

    print(
        "\n===== AUDIT DU DATASET ====="
    )

    rapport = {

        "EPFL": [],

        "PennFudan": {}
    }

    # Audit EPFL
    for video in EPFL_VIDEOS:

        resultat = auditer_video(
            video
        )

        rapport["EPFL"].append(
            resultat
        )

        print(
            f"{video.name} : "
            f"{resultat.get('lisible', False)}"
        )

    # Audit Penn-Fudan
    rapport["PennFudan"] = (
        auditer_pennfudan()
    )

    print("\nPenn-Fudan :")

    resultat_affichage = {
        cle: valeur
        for cle, valeur
        in rapport["PennFudan"].items()
        if not cle.startswith("sha256")
    }

    print(
        resultat_affichage
    )

    fichier_rapport = (
        METRICS_DIR /
        "audit_dataset.json"
    )

    with open(
        fichier_rapport,
        "w",
        encoding="utf-8"
    ) as fichier:

        json.dump(
            rapport,
            fichier,
            indent=4,
            ensure_ascii=False
        )

    print(
        "\nAudit terminé."
    )

    print(
        f"Rapport sauvegardé : "
        f"{fichier_rapport}"
    )

    return rapport


if __name__ == "__main__":

    lancer_audit()