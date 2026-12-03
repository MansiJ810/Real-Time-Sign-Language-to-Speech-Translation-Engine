"""
STEP 3 - Real-time sign -> text -> speech in an OpenCV window.

Keys (click on the camera window first):
    SPACE = speak the sentence      B = delete last word
    C     = clear sentence          Q = quit
"""
import cv2

import config
import utils

predictor = utils.SignPredictor()
stabiliser = utils.WordStabiliser(window=12, min_conf=0.80)
cap = utils.open_camera()
if cap is None:
    raise SystemExit("Could not open the webcam.")

sentence = []
print(__doc__)

while True:
    frame = utils.read_frame(cap)
    if frame is None:
        break

    label, conf, _ = predictor.predict(utils.crop_roi(frame))
    word = stabiliser.update(label, conf)
    if word:
        sentence.append(config.SIGNS.get(word, (word, ""))[0])

    shown = utils.draw_roi(frame)
    text = " ".join(sentence)
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 70), (30, 30, 30), -1)
    cv2.putText(shown, f"Sign: {label} ({conf * 100:.0f}%)", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(shown, text[-60:] or "(show a sign...)", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(shown, "SPACE speak | B back | C clear | Q quit", (10, shown.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imshow("Sign language -> speech", shown)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        sentence.clear()
    elif key == ord("b") and sentence:
        sentence.pop()
    elif key == 32:  # SPACE
        if not utils.offline_speak(text):
            print("Sentence:", text, "(install voice with:  pip install pyttsx3)")

cap.release()
cv2.destroyAllWindows()
