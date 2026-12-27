import cv2
import numpy as np


class Segmentation:

    def segmenter_grabcut(self, frame, rectangle):

        masque = np.zeros(
            frame.shape[:2],
            np.uint8
        )

        modele_bg = np.zeros(
            (1, 65),
            np.float64
        )

        modele_fg = np.zeros(
            (1, 65),
            np.float64
        )

        cv2.grabCut(
            frame,
            masque,
            rectangle,
            modele_bg,
            modele_fg,
            5,
            cv2.GC_INIT_WITH_RECT
        )

        masque_final = np.where(
            (masque == cv2.GC_FGD) |
            (masque == cv2.GC_PR_FGD),
            255,
            0
        ).astype(np.uint8)

        return masque_final

    def calculer_iou(
        self,
        masque_prediction,
        masque_reference
    ):

        prediction = masque_prediction > 0
        reference = masque_reference > 0

        intersection = np.logical_and(
            prediction,
            reference
        ).sum()

        union = np.logical_or(
            prediction,
            reference
        ).sum()

        if union == 0:
            return 1.0

        return float(intersection / union)

    def separer_composantes(self, masque):

        nombre, labels, stats, centres = (
            cv2.connectedComponentsWithStats(
                masque,
                8
            )
        )

        return nombre, labels, stats, centres

    def appliquer_watershed(self, frame, masque):

        masque_binaire = (
            masque > 0
        ).astype(np.uint8)

        # Distance transform
        distance = cv2.distanceTransform(
            masque_binaire,
            cv2.DIST_L2,
            5
        )

        # Zones centrales des objets
        _, foreground = cv2.threshold(
            distance,
            0.35 * distance.max(),
            255,
            cv2.THRESH_BINARY
        )

        foreground = foreground.astype(
            np.uint8
        )

        # Zones de fond
        noyau = np.ones(
            (3, 3),
            np.uint8
        )

        background = cv2.dilate(
            masque_binaire,
            noyau,
            iterations=2
        )

        unknown = cv2.subtract(
            background,
            foreground
        )

        # Marqueurs
        _, markers = cv2.connectedComponents(
            foreground
        )

        markers = markers + 1

        markers[unknown == 255] = 0

        # Watershed
        markers = cv2.watershed(
            frame.copy(),
            markers
        )

        return markers

    def segmenter_kmeans(self, frame, k=3):

        pixels = frame.reshape(
            (-1, 3)
        ).astype(np.float32)

        criteres = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            20,
            1.0
        )

        _, labels, centres = cv2.kmeans(
            pixels,
            k,
            None,
            criteres,
            3,
            cv2.KMEANS_PP_CENTERS
        )

        labels = labels.reshape(
            frame.shape[:2]
        )

        return labels, centres

    @staticmethod
    def lire_image_unicode(chemin):

        contenu = np.fromfile(
            str(chemin),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            contenu,
            cv2.IMREAD_COLOR
        )

        return image

    def evaluer_pennfudan(
        self,
        images_dir,
        masques_dir
    ):

        scores = []

        print(
            "\n===== EVALUATION PENN-FUDAN ====="
        )

        images = sorted(
            images_dir.glob("*.png")
        )

        images_traitees = 0
        masques_introuvables = 0
        fichiers_illisibles = 0

        for chemin_image in images:

            chemin_masque = (
                masques_dir /
                f"{chemin_image.stem}_mask.png"
            )

            if not chemin_masque.exists():

                masques_introuvables += 1

                continue

            image = self.lire_image_unicode(
                chemin_image
            )

            contenu_masque = np.fromfile(
                str(chemin_masque),
                dtype=np.uint8
            )

            masque_reference = cv2.imdecode(
                contenu_masque,
                cv2.IMREAD_GRAYSCALE
            )

            if (
                image is None or
                masque_reference is None
            ):

                fichiers_illisibles += 1

                continue

            masque_binaire = np.where(
                masque_reference > 0,
                255,
                0
            ).astype(np.uint8)

            points = cv2.findNonZero(
                masque_binaire
            )

            if points is None:
                continue

            x, y, w, h = cv2.boundingRect(
                points
            )

            marge = 5

            x = max(0, x - marge)
            y = max(0, y - marge)

            w = min(
                image.shape[1] - x,
                w + 2 * marge
            )

            h = min(
                image.shape[0] - y,
                h + 2 * marge
            )

            rectangle = (
                x,
                y,
                w,
                h
            )

            try:

                prediction = (
                    self.segmenter_grabcut(
                        image,
                        rectangle
                    )
                )

            except cv2.error:

                fichiers_illisibles += 1

                continue

            score = self.calculer_iou(
                prediction,
                masque_binaire
            )

            scores.append(score)

            images_traitees += 1

            print(
                f"{chemin_image.name} : "
                f"IoU = {score:.3f}"
            )

        print("\n===== BILAN =====")

        print(
            "Images traitées :",
            images_traitees
        )

        print(
            "Masques introuvables :",
            masques_introuvables
        )

        print(
            "Fichiers illisibles :",
            fichiers_illisibles
        )

        if scores:

            moyenne = float(
                np.mean(scores)
            )

            print(
                f"IoU moyen Penn-Fudan : "
                f"{moyenne:.3f}"
            )

            return moyenne

        print(
            "Aucune image Penn-Fudan évaluée."
        )

        return None