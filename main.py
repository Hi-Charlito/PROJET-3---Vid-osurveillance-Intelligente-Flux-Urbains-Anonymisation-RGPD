import cv2
import json

from config import (
    EPFL_VIDEOS,
    VIDEO_OUTPUT_DIR,
    PENNFUDAN_DIR,
    METRICS_DIR,
    TRIPWIRE_POSITION,
    MAX_DISTANCE,
    MAX_FRAMES_ABSENT,
    CONFIDENCE_THRESHOLD
)

from audit_dataset import lancer_audit

from m1_acquisition import AcquisitionVideo
from m2_preprocessing import Preprocessing
from m3_features import ExtractionCaracteristiques
from m4_segmentation import Segmentation
from m5_detection_privacy import DetectionPrivacy
from m6_tracking import Tracking


def traiter_video(chemin_video):

    print(
        f"\nTraitement de : "
        f"{chemin_video.name}"
    )

    acquisition = AcquisitionVideo(
        chemin_video
    )

    preprocessing = Preprocessing()

    features = ExtractionCaracteristiques()

    segmentation = Segmentation()

    detection_privacy = DetectionPrivacy(
        CONFIDENCE_THRESHOLD
    )

    tracking = Tracking(
        max_distance=MAX_DISTANCE,
        max_frames_absent=MAX_FRAMES_ABSENT,
        tripwire_position=TRIPWIRE_POSITION
    )

    largeur, hauteur = (
        acquisition.obtenir_dimensions()
    )

    fps = acquisition.obtenir_fps()

    if fps <= 0:
        fps = 25

    chemin_sortie = (
        VIDEO_OUTPUT_DIR /
        f"resultat_{chemin_video.stem}.avi"
    )

    codec = cv2.VideoWriter_fourcc(
        *"XVID"
    )

    writer = cv2.VideoWriter(
        str(chemin_sortie),
        codec,
        fps,
        (largeur, hauteur)
    )

    if not writer.isOpened():

        print(
            "Erreur : impossible de créer "
            "la vidéo de sortie."
        )

        acquisition.liberer()

        return

    # Accumulation des temps de benchmark
    temps_benchmark = {

        "Frame Difference": 0.0,

        "MOG2": 0.0,

        "KNN": 0.0
    }

    nombre_frames = 0

    try:

        while True:

            frame = acquisition.lire_frame()

            if frame is None:
                break

            frame_originale = frame.copy()

            # =========================
            # M1 : ACQUISITION
            # =========================

            histogramme_hsv = (
                acquisition.histogramme_hsv(
                    frame_originale
                )
            )

            # =========================
            # M2 : PREPROCESSING
            # =========================

            frame_pretraitee = (
                preprocessing.traiter(
                    frame_originale
                )
            )

            # =========================
            # M3 : CARACTERISTIQUES
            # =========================

            contours, edges = (
                features.detecter_contours(
                    frame_pretraitee
                )
            )

            lignes = (
                features.detecter_lignes(
                    edges
                )
            )

            points_orb, descripteurs = (
                features.detecter_points_orb(
                    frame_pretraitee
                )
            )

            points_fast = (
                features.detecter_points_fast(
                    frame_pretraitee
                )
            )

            enveloppes = (
                features.enveloppe_convexe(
                    contours
                )
            )

            # =========================
            # M5 : DETECTION
            # =========================

            detections = (
                detection_privacy.detecter_pietons(
                    frame_pretraitee
                )
            )

            # =========================
            # ANONYMISATION
            # =========================

            frame_anonymisee = (
                detection_privacy.anonymiser(
                    frame_originale,
                    detections,
                    mode="flou"
                )
            )

            # =========================
            # M6 : TRACKING
            # =========================

            objets = tracking.suivre(
                detections,
                largeur
            )

            compteur, ligne = (
                tracking.compter_passages(
                    objets,
                    largeur
                )
            )

            # =========================
            # HEATMAP FARNEBACK
            # =========================

            frame_heatmap = (
                tracking.creer_heatmap(
                    frame_originale
                )
            )

            # =========================
            # LUCAS-KANADE
            # =========================

            points_lk = (
                tracking.appliquer_lucas_kanade(
                    frame_originale
                )
            )

            if points_lk is not None:

                for point in points_lk:

                    x, y = point.ravel()

                    cv2.circle(
                        frame_anonymisee,
                        (int(x), int(y)),
                        2,
                        (255, 255, 0),
                        -1
                    )

            # =========================
            # BENCHMARK MOUVEMENT
            # =========================

            benchmark = (
                tracking.benchmark_mouvement(
                    frame_originale
                )
            )

            for nom, resultat in benchmark.items():

                temps_benchmark[nom] += (
                    resultat["latence_ms"]
                )

            # =========================
            # AFFICHAGE TRIPWIRE
            # =========================

            cv2.line(
                frame_anonymisee,
                (ligne, 0),
                (ligne, hauteur),
                (0, 0, 255),
                2
            )

            # =========================
            # AFFICHAGE DES IDs
            # =========================

            for identifiant, centre in (
                objets.items()
            ):

                cv2.circle(
                    frame_anonymisee,
                    centre,
                    4,
                    (255, 0, 0),
                    -1
                )

                cv2.putText(
                    frame_anonymisee,
                    str(identifiant),
                    centre,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

            # =========================
            # HUD
            # =========================

            cv2.putText(
                frame_anonymisee,
                f"Passages : {compteur}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame_anonymisee,
                f"Gauche -> Droite : "
                f"{tracking.compteur_gauche_droite}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame_anonymisee,
                f"Droite -> Gauche : "
                f"{tracking.compteur_droite_gauche}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # =========================
            # INTEGRATION HEATMAP
            # =========================

            vignette = cv2.resize(
                frame_heatmap,
                (
                    max(1, largeur // 4),
                    max(1, hauteur // 4)
                )
            )

            vh, vw = vignette.shape[:2]

            frame_anonymisee[
                0:vh,
                largeur-vw:largeur
            ] = vignette

            # =========================
            # ECRITURE VIDEO
            # =========================

            writer.write(
                frame_anonymisee
            )

            # =========================
            # AFFICHAGE
            # =========================

            cv2.imshow(
                "SmartCity - Surveillance",
                frame_anonymisee
            )

            cv2.imshow(
                "SmartCity - Heatmap",
                frame_heatmap
            )

            nombre_frames += 1

            if cv2.waitKey(1) == 27:
                break

    finally:

        acquisition.liberer()

        writer.release()

    # =========================
    # SAUVEGARDE BENCHMARK
    # =========================

    rapport_benchmark = {}

    for nom, temps_total in (
        temps_benchmark.items()
    ):

        latence_moyenne = (
            temps_total /
            max(nombre_frames, 1)
        )

        fps_moyen = (
            1000 /
            (latence_moyenne + 1e-8)
        )

        rapport_benchmark[nom] = {

            "latence_moyenne_ms": (
                latence_moyenne
            ),

            "FPS_moyen": fps_moyen
        }

    rapport = {

        "video": chemin_video.name,

        "frames_traitees": nombre_frames,

        "benchmark": rapport_benchmark,

        "passages_gauche_droite": (
            tracking.compteur_gauche_droite
        ),

        "passages_droite_gauche": (
            tracking.compteur_droite_gauche
        )
    }

    fichier_benchmark = (
        METRICS_DIR /
        f"benchmark_{chemin_video.stem}.json"
    )

    with open(
        fichier_benchmark,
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
        f"\nVidéo sauvegardée : "
        f"{chemin_sortie}"
    )

    print(
        f"Benchmark sauvegardé : "
        f"{fichier_benchmark}"
    )


def main():

    print(
        "===== DEBUT DU PROJET SMARTCITY ====="
    )

    # 1. Audit
    rapport = lancer_audit()

    # 2. Evaluation Penn-Fudan
    segmentation = Segmentation()

    images_dir = (
        PENNFUDAN_DIR / "PNGImages"
    )

    masques_dir = (
        PENNFUDAN_DIR / "PedMasks"
    )

    if (
        images_dir.exists() and
        masques_dir.exists()
    ):

        segmentation.evaluer_pennfudan(
            images_dir,
            masques_dir
        )

    # 3. Traitement des vidéos EPFL
    for chemin_video in EPFL_VIDEOS:

        if not chemin_video.exists():

            print(
                f"Vidéo ignorée : "
                f"{chemin_video.name}"
            )

            continue

        traiter_video(
            chemin_video
        )

    cv2.destroyAllWindows()

    print(
        "\n===== FIN DU PROJET ====="
    )


if __name__ == "__main__":

    main()