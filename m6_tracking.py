import cv2
import numpy as np
import time


class Tracking:

    def __init__(
        self,
        max_distance=70,
        max_frames_absent=10,
        tripwire_position=0.5
    ):

        self.objets = {}

        self.id_suivant = 0

        self.compteur_gauche_droite = 0
        self.compteur_droite_gauche = 0

        self.max_distance = max_distance
        self.max_frames_absent = max_frames_absent

        self.tripwire_position = tripwire_position

        self.background_mog2 = (
            cv2.createBackgroundSubtractorMOG2(
                history=500,
                varThreshold=50,
                detectShadows=True
            )
        )

        self.background_knn = (
            cv2.createBackgroundSubtractorKNN(
                history=500,
                dist2Threshold=400,
                detectShadows=True
            )
        )

        self.heatmap = None

        # État propre à Lucas-Kanade
        self.lk_previous_gray = None
        self.lk_previous_points = None

        # État propre à Farneback
        self.flow_previous_gray = None

        # CamShift
        self.camshift_window = None
        self.camshift_hist = None

        # Frame Difference
        self.previous_benchmark = None

    @staticmethod
    def calculer_centre(bbox):

        x, y, w, h = bbox

        centre_x = x + w // 2
        centre_y = y + h // 2

        return centre_x, centre_y

    @staticmethod
    def produit_vectoriel(a, b, p):

        return (
            (b[0] - a[0]) *
            (p[1] - a[1])
            -
            (b[1] - a[1]) *
            (p[0] - a[0])
        )

    def suivre(self, detections, largeur):

        ligne = int(
            largeur * self.tripwire_position
        )

        nouveaux_centres = []

        for detection in detections:

            centre = self.calculer_centre(
                detection[:4]
            )

            nouveaux_centres.append(
                centre
            )

        associations = []

        for identifiant, objet in self.objets.items():

            ancien_centre = objet["centre"]

            for index, nouveau_centre in enumerate(
                nouveaux_centres
            ):

                distance = np.linalg.norm(
                    np.array(ancien_centre) -
                    np.array(nouveau_centre)
                )

                if distance < self.max_distance:

                    associations.append(
                        (
                            distance,
                            identifiant,
                            index
                        )
                    )

        associations.sort(
            key=lambda element: element[0]
        )

        ids_utilises = set()

        detections_utilisees = set()

        for distance, identifiant, index in associations:

            if identifiant in ids_utilises:
                continue

            if index in detections_utilisees:
                continue

            ancien_centre = self.objets[
                identifiant
            ]["centre"]

            nouveau_centre = nouveaux_centres[
                index
            ]

            # Tripwire vertical
            point_a = (ligne, 0)
            point_b = (ligne, 1)

            ancien_cote = (
                self.produit_vectoriel(
                    point_a,
                    point_b,
                    ancien_centre
                )
            )

            nouveau_cote = (
                self.produit_vectoriel(
                    point_a,
                    point_b,
                    nouveau_centre
                )
            )

            # Gauche vers droite
            if (
                ancien_cote > 0 and
                nouveau_cote <= 0
            ):

                self.compteur_gauche_droite += 1

            # Droite vers gauche
            elif (
                ancien_cote < 0 and
                nouveau_cote >= 0
            ):

                self.compteur_droite_gauche += 1

            self.objets[identifiant].update(
                {
                    "centre": nouveau_centre,
                    "bbox": tuple(
                        detections[index][:4]
                    ),
                    "absent": 0
                }
            )

            ids_utilises.add(
                identifiant
            )

            detections_utilisees.add(
                index
            )

        # Gestion des absences
        for identifiant in list(
            self.objets.keys()
        ):

            if identifiant not in ids_utilises:

                self.objets[
                    identifiant
                ]["absent"] += 1

                if (
                    self.objets[identifiant]["absent"]
                    > self.max_frames_absent
                ):

                    del self.objets[
                        identifiant
                    ]

        # Création des nouveaux IDs
        for index, centre in enumerate(
            nouveaux_centres
        ):

            if index not in detections_utilisees:

                self.objets[
                    self.id_suivant
                ] = {

                    "centre": centre,

                    "bbox": tuple(
                        detections[index][:4]
                    ),

                    "absent": 0
                }

                self.id_suivant += 1

        resultats = {}

        for identifiant, objet in self.objets.items():

            resultats[
                identifiant
            ] = objet["centre"]

        return resultats

    def compter_passages(self, objets, largeur):

        ligne = int(
            largeur * self.tripwire_position
        )

        total = (
            self.compteur_gauche_droite +
            self.compteur_droite_gauche
        )

        return total, ligne

    def creer_heatmap(self, frame):

        gris = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        if self.flow_previous_gray is None:

            self.flow_previous_gray = gris

            self.heatmap = np.zeros(
                gris.shape,
                dtype=np.float32
            )

            return frame.copy()

        flow = cv2.calcOpticalFlowFarneback(
            self.flow_previous_gray,
            gris,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0
        )

        magnitude, angle = cv2.cartToPolar(
            flow[..., 0],
            flow[..., 1]
        )

        self.heatmap += magnitude

        heatmap_normalisee = cv2.normalize(
            self.heatmap,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        heatmap_normalisee = (
            heatmap_normalisee.astype(
                np.uint8
            )
        )

        heatmap_colorisee = cv2.applyColorMap(
            heatmap_normalisee,
            cv2.COLORMAP_JET
        )

        self.flow_previous_gray = gris

        return cv2.addWeighted(
            frame,
            0.65,
            heatmap_colorisee,
            0.35,
            0
        )

    def benchmark_mouvement(self, frame):

        gris = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        if self.previous_benchmark is None:

            self.previous_benchmark = gris

        resultats = {}

        # Frame Difference
        debut = time.perf_counter()

        masque_difference = cv2.absdiff(
            gris,
            self.previous_benchmark
        )

        temps_difference = (
            time.perf_counter() - debut
        ) * 1000

        resultats["Frame Difference"] = {
            "latence_ms": temps_difference,
            "FPS": 1000 / (
                temps_difference + 1e-8
            ),
            "masque": masque_difference
        }

        # MOG2
        debut = time.perf_counter()

        masque_mog2 = (
            self.background_mog2.apply(
                frame
            )
        )

        # Suppression des ombres (valeur 127)
        masque_mog2 = cv2.threshold(
            masque_mog2,
            200,
            255,
            cv2.THRESH_BINARY
        )[1]

        temps_mog2 = (
            time.perf_counter() - debut
        ) * 1000

        resultats["MOG2"] = {
            "latence_ms": temps_mog2,
            "FPS": 1000 / (
                temps_mog2 + 1e-8
            ),
            "masque": masque_mog2
        }

        # KNN
        debut = time.perf_counter()

        masque_knn = (
            self.background_knn.apply(
                frame
            )
        )

        masque_knn = cv2.threshold(
            masque_knn,
            200,
            255,
            cv2.THRESH_BINARY
        )[1]

        temps_knn = (
            time.perf_counter() - debut
        ) * 1000

        resultats["KNN"] = {
            "latence_ms": temps_knn,
            "FPS": 1000 / (
                temps_knn + 1e-8
            ),
            "masque": masque_knn
        }

        self.previous_benchmark = gris

        return resultats

    def initialiser_camshift(self, frame, bbox):

        x, y, w, h = map(
            int,
            bbox
        )

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        roi = hsv[
            y:y+h,
            x:x+w
        ]

        self.camshift_hist = cv2.calcHist(
            [roi],
            [0],
            None,
            [180],
            [0, 180]
        )

        cv2.normalize(
            self.camshift_hist,
            self.camshift_hist,
            0,
            255,
            cv2.NORM_MINMAX
        )

        self.camshift_window = (
            x,
            y,
            w,
            h
        )

    def appliquer_camshift(self, frame):

        if (
            self.camshift_hist is None or
            self.camshift_window is None
        ):

            return None

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        back_projection = cv2.calcBackProject(
            [hsv],
            [0],
            self.camshift_hist,
            [0, 180],
            1
        )

        criteres = (
            cv2.TERM_CRITERIA_EPS |
            cv2.TERM_CRITERIA_COUNT,
            10,
            1
        )

        resultat, self.camshift_window = (
            cv2.CamShift(
                back_projection,
                self.camshift_window,
                criteres
            )
        )

        return resultat

    def appliquer_lucas_kanade(self, frame):

        gris = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        if self.lk_previous_gray is None:

            self.lk_previous_gray = gris

            self.lk_previous_points = (
                cv2.goodFeaturesToTrack(
                    gris,
                    maxCorners=100,
                    qualityLevel=0.3,
                    minDistance=7
                )
            )

            return None

        if self.lk_previous_points is None:

            self.lk_previous_points = (
                cv2.goodFeaturesToTrack(
                    self.lk_previous_gray,
                    maxCorners=100,
                    qualityLevel=0.3,
                    minDistance=7
                )
            )

        if self.lk_previous_points is None:

            self.lk_previous_gray = gris

            return None

        points, status, erreurs = (
            cv2.calcOpticalFlowPyrLK(
                self.lk_previous_gray,
                gris,
                self.lk_previous_points,
                None
            )
        )

        points_valides = None

        if points is not None and status is not None:

            points_valides = points[
                status.flatten() == 1
            ]

            self.lk_previous_points = (
                points_valides.reshape(
                    -1,
                    1,
                    2
                )
            )

        self.lk_previous_gray = gris

        return points_valides