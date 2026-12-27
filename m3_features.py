import cv2
import numpy as np


class ExtractionCaracteristiques:

    def detecter_contours(self, frame):

        gris = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gris,
            50,
            150
        )

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        return contours, edges

    def detecter_lignes(self, edges):

        lignes = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            50,
            minLineLength=30,
            maxLineGap=10
        )

        return lignes

    def detecter_points_orb(self, frame):

        gris = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        orb = cv2.ORB_create()

        points, descripteurs = orb.detectAndCompute(
            gris,
            None
        )

        return points, descripteurs

    def detecter_points_fast(self, frame):

        gris = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        detecteur = cv2.FastFeatureDetector_create()

        points = detecteur.detect(
            gris,
            None
        )

        return points

    def enveloppe_convexe(self, contours):

        enveloppes = []

        for contour in contours:

            if len(contour) >= 3:

                enveloppe = cv2.convexHull(
                    contour
                )

                enveloppes.append(
                    enveloppe
                )

        return enveloppes

    def dessiner_contours(self, frame, contours):

        resultat = frame.copy()

        cv2.drawContours(
            resultat,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        return resultat

    def dessiner_lignes(self, frame, lignes):

        resultat = frame.copy()

        if lignes is not None:

            for ligne in lignes:

                x1, y1, x2, y2 = ligne[0]

                cv2.line(
                    resultat,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

        return resultat