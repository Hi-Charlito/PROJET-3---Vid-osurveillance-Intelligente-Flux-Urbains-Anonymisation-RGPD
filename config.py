from pathlib import Path

# Dossier principal du projet
BASE_DIR = Path(__file__).resolve().parent

# Datasets
EPFL_DIR = BASE_DIR / "data" / "EPFL"
PENNFUDAN_DIR = BASE_DIR / "data" / "PennFudanPed"

# Dossiers de sortie
OUTPUT_DIR = BASE_DIR / "outputs"
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"
METRICS_DIR = OUTPUT_DIR / "metrics"

# Création automatique des dossiers
VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# Vidéos EPFL
EPFL_VIDEOS = [
    EPFL_DIR / "match5-c0.avi",
    EPFL_DIR / "match5-c1.avi",
    EPFL_DIR / "match5-c2.avi",
    EPFL_DIR / "match5-c3.avi"
]

# Paramètres du prétraitement
BLUR_KERNEL = (5, 5)
CLAHE_CLIP_LIMIT = 2.0

# Paramètres de détection
CONFIDENCE_THRESHOLD = 0.0
NMS_THRESHOLD = 0.45

# Paramètres de tracking
MAX_DISTANCE = 70
MAX_FRAMES_ABSENT = 10

# Position du Tripwire
TRIPWIRE_POSITION = 0.5