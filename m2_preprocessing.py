import cv2

from config import BLUR_KERNEL, CLAHE_CLIP_LIMIT


class Preprocessing:

    def ameliorer_contraste(self, frame):

        lab = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2LAB
        )

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=(8, 8)
        )

        l = clahe.apply(l)

        image = cv2.merge(
            (l, a, b)
        )

        return cv2.cvtColor(
            image,
            cv2.COLOR_LAB2BGR
        )

    def appliquer_flou(self, frame):

        return cv2.GaussianBlur(
            frame,
            BLUR_KERNEL,
            0
        )

    def appliquer_morphologie(self, masque):

        noyau = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (3, 3)
        )

        ouverture = cv2.morphologyEx(
            masque,
            cv2.MORPH_OPEN,
            noyau
        )

        fermeture = cv2.morphologyEx(
            ouverture,
            cv2.MORPH_CLOSE,
            noyau
        )

        return fermeture

    def traiter(self, frame):

        contraste = self.ameliorer_contraste(
            frame
        )

        flou = self.appliquer_flou(
            contraste
        )

        return flou