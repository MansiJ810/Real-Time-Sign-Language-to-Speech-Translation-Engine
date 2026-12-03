"""
STEP 1 - Collect your own training images with the webcam.

Keys (click on the camera window first so it has focus):
    N  = next sign        P  = previous sign
    S  = start / stop automatic capture
    Q  = quit (also builds data/dataset_index.csv)
"""
import time
import argparse

import cv2
import pandas as pd

import config
import utils

parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=250, help="target images per sign")
parser.add_argument("--every", type=int, default=2, help="save 1 image every N frames while capturing")
args = parser.parse_args()

signs = list(config.SIGNS.keys())
for s in signs:
    (config.IMAGES_DIR / s).mkdir(parents=True, exist_ok=True)


def count_images(sign):
    return len(list((config.IMAGES_DIR / sign).glob("*.png")))


def build_index():
    rows = [{"path": str(p.relative_to(config.BASE_DIR)), "label": p.parent.name}
            for p in sorted(config.IMAGES_DIR.glob("*/*.png"))]
    df = pd.DataFrame(rows, columns=["path", "label"])
    df.to_csv(config.DATASET_CSV, index=False)
    print("\nImages per sign:")
    print(df["label"].value_counts().to_string() if len(df) else "  (none)")
    print(f"\nSaved {config.DATASET_CSV}")


cap = utils.open_camera()
if cap is None:
    raise SystemExit("Could not open the webcam. Close other apps using it (Zoom/Teams) "
                     "or change CAMERA_INDEX in config.py.")

idx, capturing, frame_no = 0, False, 0
print(__doc__)

while True:
    frame = utils.read_frame(cap)
    if frame is None:
        print("Camera frame not received.")
        break
    sign = signs[idx]
    have = count_images(sign)
    roi = utils.crop_roi(frame)
    small = utils.preprocess(roi)

    if capturing:
        frame_no += 1
        if frame_no % args.every == 0:
            name = f"{int(time.time() * 1000)}.png"
            utils.imwrite_png(config.IMAGES_DIR / sign / name, small)
            have += 1
        if have >= args.samples:
            capturing = False

    display = utils.draw_roi(frame.copy(), (0, 0, 255) if capturing else (0, 255, 0))
    # "what the model sees" preview in the top-left corner
    preview = cv2.cvtColor(cv2.resize(small, (128, 128)), cv2.COLOR_GRAY2BGR)
    display[10:138, 10:138] = preview

    status = "CAPTURING..." if capturing else "paused (press S)"
    cv2.putText(display, f"Sign: {sign}  [{idx + 1}/{len(signs)}]", (10, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(display, f"Images: {have}/{args.samples}   {status}", (10, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display, config.SIGNS[sign][1][:48], (10, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)
    cv2.putText(display, "N next | P prev | S start/stop | Q quit", (10, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow("Collect data", display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("n"):
        idx, capturing = (idx + 1) % len(signs), False
    elif key == ord("p"):
        idx, capturing = (idx - 1) % len(signs), False
    elif key == ord("s"):
        capturing, frame_no = not capturing, 0

cap.release()
cv2.destroyAllWindows()
build_index()
