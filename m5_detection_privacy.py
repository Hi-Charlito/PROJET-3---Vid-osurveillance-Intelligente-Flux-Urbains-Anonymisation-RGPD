import cv2
import numpy as np


class DetectionPrivacy:

    def __init__(self, seuil_confiance=0.0):

        self.hog = cv2.HOGDescriptor()

        self.hog.setSVMDetector(
            cv2.HOGDescriptor_getDefaultPeopleDetector()
        )

        self.seuil_confiance = seuil_confiance

    def nms(self, detections, seuil_iou=0.45):

        if len(detections) == 0:
            return []

        boxes = np.array(
            [d[:4] for d in detections],
            dtype=float
        )

        scores = np.array(
            [d[4] for d in detections],
            dtype=float
        )

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]

        x2 = x1 + boxes[:, 2]
        y2 = y1 + boxes[:, 3]

        surfaces = (
            boxes[:, 2] *
            boxes[:, 3]
        )

        ordre = scores.argsort()[::-1]

        retenues = []

        while len(ordre) > 0:

            i = ordre[0]

            retenues.append(
                int(i)
            )

            if len(ordre) == 1:
                break

            reste = ordre[1:]

            xx1 = np.maximum(
                x1[i],
                x1[reste]
            )

            yy1 = np.maximum(
                y1[i],
                y1[reste]
            )

            xx2 = np.minimum(
                x2[i],
                x2[reste]
            )

            yy2 = np.minimum(
                y2[i],
                y2[reste]
            )

            largeur = np.maximum(
                0,
                xx2 - xx1
            )

            hauteur = np.maximum(
                0,
                yy2 - yy1
            )

            intersection = (
                largeur * hauteur
            )

            iou = intersection / (
                surfaces[i] +
                surfaces[reste] -
                intersection +
                1e-8
            )

            ordre = reste[
                iou <= seuil_iou
            ]

        return [
            detections[i]
            for i in retenues
        ]

    def detecter_pietons(self, frame):

        rectangles, poids = (
            self.hog.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05
            )
        )

        detections = []

        for rectangle, confiance in zip(
            rectangles,
            poids
        ):

            x, y, w, h = rectangle

            confiance = float(
                np.asarray(confiance).reshape(-1)[0]
            )

            if confiance >= self.seuil_confiance:

                detections.append(
                    (
                        int(x),
                        int(y),
                        int(w),
                        int(h),
                        confiance
                    )
                )

        detections = self.nms(
            detections
        )

        return detections

    def anonymiser(
        self,
        frame,
        detections,
        mode="flou"
    ):

        resultat = frame.copy()

        for x, y, w, h, confiance in detections:

            x1 = max(0, x)
            y1 = max(0, y)

            x2 = min(
                frame.shape[1],
                x + w
            )

            y2 = min(
                frame.shape[0],
                y + h
            )

            zone = resultat[
                y1:y2,
                x1:x2
            ]

            if zone.size == 0:
                continue

            if mode == "pixelisation":

                petit = cv2.resize(
                    zone,
                    (
                        max(1, zone.shape[1] // 12),
                        max(1, zone.shape[0] // 12)
                    ),
                    interpolation=cv2.INTER_NEAREST
                )

                anonymisee = cv2.resize(
                    petit,
                    (
                        zone.shape[1],
                        zone.shape[0]
                    ),
                    interpolation=cv2.INTER_NEAREST
                )

            elif mode == "adaptatif":

                # Anonymisation renforcée de la tête
                hauteur_tete = max(
                    1,
                    int(zone.shape[0] * 0.30)
                )

                anonymisee = zone.copy()

                tete = zone[
                    0:hauteur_tete,
                    :
                ]

                tete_floue = cv2.GaussianBlur(
                    tete,
                    (31, 31),
                    0
                )

                anonymisee[
                    0:hauteur_tete,
                    :
                ] = tete_floue

            else:

                anonymisee = cv2.GaussianBlur(
                    zone,
                    (31, 31),
                    0
                )

            resultat[
                y1:y2,
                x1:x2
            ] = anonymisee

            # Rectangle de visualisation
            cv2.rectangle(
                resultat,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                1
            )

        return resultat

    @staticmethod
    def calculer_precision_recall_f1(
        predictions,
        references,
        seuil_iou=0.5
    ):

        def calculer_iou(a, b):

            ax, ay, aw, ah = a[:4]
            bx, by, bw, bh = b[:4]

            x1 = max(ax, bx)
            y1 = max(ay, by)

            x2 = min(
                ax + aw,
                bx + bw
            )

            y2 = min(
                ay + ah,
                by + bh
            )

            intersection = (
                max(0, x2 - x1) *
                max(0, y2 - y1)
            )

            union = (
                aw * ah +
                bw * bh -
                intersection
            )

            return intersection / (
                union + 1e-8
            )

        references = list(references)

        utilisees = set()

        tp = 0

        for prediction in predictions:

            meilleur_index = None
            meilleur_score = 0

            for index, reference in enumerate(
                references
            ):

                if index in utilisees:
                    continue

                score = calculer_iou(
                    prediction,
                    reference
                )

                if score > meilleur_score:

                    meilleur_score = score

                    meilleur_index = index

            if (
                meilleur_index is not None and
                meilleur_score >= seuil_iou
            ):

                tp += 1

                utilisees.add(
                    meilleur_index
                )

        fp = len(predictions) - tp

        fn = len(references) - tp

        precision = tp / (
            tp + fp + 1e-8
        )

        recall = tp / (
            tp + fn + 1e-8
        )

        f1 = (
            2 * precision * recall /
            (precision + recall + 1e-8)
        )

        return {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "F1": f1
        }