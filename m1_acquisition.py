import cv2
import numpy as np


class AcquisitionVideo:

    def __init__(self, chemin_video):
        self.capture = cv2.VideoCapture(str(chemin_video))

    def lire_frame(self):
        ret, frame = self.capture.read()

        if not ret:
            return None

        return frame

    def obtenir_fps(self):
        return self.capture.get(cv2.CAP_PROP_FPS)

    def obtenir_dimensions(self):
        largeur = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        hauteur = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        return largeur, hauteur

    def histogramme_hsv(self, frame):

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        histogramme = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [50, 60],
            [0, 180, 0, 256]
        )

        cv2.normalize(
            histogramme,
            histogramme,
            0,
            1,
            cv2.NORM_MINMAX
        )

        return histogramme

    def creer_masque_polygonal(self, frame, points):

        masque = np.zeros(
            frame.shape[:2],
            dtype=np.uint8
        )

        cv2.fillPoly(
            masque,
            [np.array(points, dtype=np.int32)],
            255
        )

        resultat = cv2.bitwise_and(
            frame,
            frame,
            mask=masque
        )

        return resultat

    def liberer(self):
        self.capture.release()