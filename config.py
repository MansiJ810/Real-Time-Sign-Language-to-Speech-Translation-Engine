"""
Central settings for the project. Edit SIGNS to change what the system recognises.
Each sign:  LABEL -> (text that is spoken / shown, how to make the hand pose)
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
MODEL_DIR = BASE_DIR / "models"

DATASET_CSV = DATA_DIR / "dataset_index.csv"
MODEL_PATH = MODEL_DIR / "sign_model.keras"
LABELS_PATH = MODEL_DIR / "labels.json"
HISTORY_CSV = MODEL_DIR / "training_history.csv"
REPORT_CSV = MODEL_DIR / "classification_report.csv"
CONFUSION_PNG = MODEL_DIR / "confusion_matrix.png"
CURVES_PNG = MODEL_DIR / "training_curves.png"

IMG_SIZE = 64            # model input is IMG_SIZE x IMG_SIZE grayscale
CAMERA_INDEX = 0         # 0 = built-in laptop webcam; try 1 for an external one

# "NOTHING" is the empty-box class. Keep it - it stops random predictions.
SIGNS = {
    "NOTHING":    ("",           "Empty box - no hand (also try your face / a resting hand)"),
    "HELLO":      ("Hello",      "Open palm, fingers spread wide"),
    "YES":        ("Yes",        "Closed fist"),
    "NO":         ("No",         "Only the index finger pointing up"),
    "GOOD":       ("Good",       "Thumbs up"),
    "PEACE":      ("Peace",      "V sign (index + middle finger)"),
    "I_LOVE_YOU": ("I love you", "Thumb, index finger and little finger out"),
    "THANK_YOU":  ("Thank you",  "Three fingers up (index, middle, ring)"),
    "HELP":       ("Help",       "Thumb and little finger out ('call me' shape)"),
    "OK":         ("Okay",       "Thumb and index finger touching in a circle"),
}

# Languages offered in the web app (needs internet for translation + voice)
LANGUAGES = {
    "English": "en", "Hindi": "hi", "Bengali": "bn", "Marathi": "mr",
    "Gujarati": "gu", "Tamil": "ta", "Telugu": "te", "Spanish": "es",
    "French": "fr", "German": "de",
}
