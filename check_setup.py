"""Run this first:  python check_setup.py   - it tells you if everything is installed correctly."""
import sys
import importlib

print(f"Python {sys.version.split()[0]}  ({sys.executable})\n")
if sys.version_info >= (3, 14):
    print("!! Python 3.14+ detected. TensorFlow may not install on it. Use Python 3.13 (see README).\n")

ok = True
for name in ["tensorflow", "cv2", "numpy", "pandas", "sklearn", "matplotlib",
             "streamlit", "gtts", "deep_translator"]:
    try:
        mod = importlib.import_module(name)
        print(f"  OK       {name:16s} {getattr(mod, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  MISSING  {name:16s} -> {type(e).__name__}: {e}")

print()
try:
    import utils
    cap = utils.open_camera()
    frame = utils.read_frame(cap) if cap else None
    if frame is None:
        ok = False
        print("  CAMERA   could not read from the webcam (close Zoom/Teams/Camera app, or change CAMERA_INDEX)")
    else:
        print(f"  CAMERA   OK ({frame.shape[1]}x{frame.shape[0]})")
    if cap:
        cap.release()
except Exception as e:
    ok = False
    print("  CAMERA   check failed:", e)

print("\nALL GOOD - go to step 1 (python collect_data.py)" if ok else "\nFix the items above, then run this again.")
