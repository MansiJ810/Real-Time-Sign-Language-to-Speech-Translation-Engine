# 🤟 Real-Time Sign Language → Speech Translation Engine

A final-year project that watches your hand through the webcam, recognises the sign with a
**TensorFlow CNN**, builds a sentence, **translates** it (English, Hindi, and 8 more languages)
and **speaks** it aloud. It runs as a desktop OpenCV app **and** as a **Streamlit** web app.

| Stage | Library |
|---|---|
| Webcam capture, hand-box crop, preprocessing | OpenCV |
| Dataset index, training reports, charts | pandas, scikit-learn, matplotlib |
| Sign classification (CNN) | TensorFlow / Keras |
| Web app | Streamlit |
| Translation + voice | deep-translator, gTTS (internet needed) · pyttsx3 (optional, offline) |

**Pipeline:** Webcam → crop hand box → 64×64 grayscale → CNN → stabiliser (removes flicker) → word → sentence → translate → speech.

---

## ⚠️ READ FIRST: which Python version?

You asked for the latest Python. **Python 3.14 is the newest, but TensorFlow does not publish
installers (wheels) for it yet** (checked Nov 2026: `pip install tensorflow` on 3.14 fails with
"No matching distribution found"). TensorFlow's newest supported version is **Python 3.13**, so
**use Python 3.13** for this project. It is the newest version on which everything here installs.
You can keep 3.14 installed too; we create an isolated environment that uses 3.13.

---

## PART A: One-time setup (Windows 10/11)

### A1. Install Python 3.13
1. Open your browser → go to **https://www.python.org/downloads/windows/**
2. Under *Stable Releases* find the newest **Python 3.13.x** → click **Windows installer (64-bit)**.
   (If you only see 3.14 on the front page, scroll down on the Windows page to the 3.13.x line.)
3. Double-click the downloaded `.exe`.
4. ✅ **Tick "Add python.exe to PATH"** (bottom of the first window). This is the most important click.
5. Click **Install Now** → wait → **Close**.
6. Check it worked: press **Windows key**, type `cmd`, press **Enter**. In the black window type:
   ```
   py -3.13 --version
   ```
   You should see `Python 3.13.x`. If you see "No suitable Python runtime found", re-run the installer.

### A2. Install VS Code
1. Go to **https://code.visualstudio.com** → **Download for Windows** → run it → Next, Next, Install.
2. Open VS Code → press **Ctrl + Shift + X** (Extensions) → search **Python** → install the one by **Microsoft**.

### A3. Put the project on your laptop
1. Unzip `sign_speech_translator.zip` to a simple place, e.g. `C:\Projects\sign_speech_translator`
   (avoid very long folder names).
2. In VS Code: **File → Open Folder…** → choose that `sign_speech_translator` folder → **Select Folder** → click **Yes, I trust the authors**.
3. On the left (Explorer) you should see `app.py`, `collect_data.py`, `train_model.py`, etc.

### A4. Open a terminal inside VS Code (use Command Prompt, not PowerShell)
1. Press **Ctrl + Shift + P** → type `Terminal: Select Default Profile` → press Enter → choose **Command Prompt**.
2. Press **Ctrl + `** (the key above Tab) or menu **Terminal → New Terminal**. If an old terminal was already open, click the 🗑 trash icon on its right first, then open a new one.
3. At the bottom you should see a path like `C:\Projects\sign_speech_translator>`. **All commands below are typed here, then Enter.**

### A5. Create the virtual environment (a private box for this project's libraries)
```
py -3.13 -m venv .venv
```
Wait ~20 seconds (a `.venv` folder appears on the left). Then activate it:
```
.venv\Scripts\activate
```
The line now starts with `(.venv)`. **Every time you reopen VS Code, run the activate line again.**

Tell VS Code to use it: **Ctrl + Shift + P** → `Python: Select Interpreter` → pick the one that says `.venv`.

### A6. Install all libraries
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This downloads ~600 MB and takes 5–15 minutes. Wait for `Successfully installed ...`.
Optional offline voice for the desktop app: `pip install pyttsx3`

### A7. Check everything works
```
python check_setup.py
```
You want every line to say `OK`, a `CAMERA OK` line, and finally **ALL GOOD**.
(Windows may ask permission to use the camera: click Allow.)

---

## PART B: Run the project (always in this order)

Make sure the terminal shows `(.venv)` first.

### STEP 1: Collect your data (≈15 minutes)
```
python collect_data.py
```
A camera window opens with a **green box** on the right. **Click on that window once** (so it listens to your keys), then:

| Key | Action |
|---|---|
| `S` | start / stop automatic image capture (box turns red while capturing) |
| `N` / `P` | next / previous sign |
| `Q` | quit and save |

For each sign (the top-left text shows its name and how to make it):
1. Make the pose **inside the green box**, press **S**.
2. Slowly **move/rotate your hand a little, move closer/farther**. It captures until it reaches 250 images, then stops by itself.
3. Press **N** for the next sign. Start with `NOTHING` (empty box; also record your face, a resting hand, a bottle in the box).
4. After all signs press **Q**.

The signs and how to make them:

| Label | Pose | Spoken as |
|---|---|---|
| NOTHING | empty box | (ignored) |
| HELLO | open palm, fingers spread | Hello |
| YES | closed fist | Yes |
| NO | only index finger up | No |
| GOOD | thumbs up | Good |
| PEACE | V sign | Peace |
| I_LOVE_YOU | thumb + index + little finger out | I love you |
| THANK_YOU | three fingers up | Thank you |
| HELP | thumb + little finger out | Help |
| OK | thumb and index forming a circle | Okay |

**Tips for 90%+ accuracy:** plain wall behind you · good front light (not a window behind you) ·
record at **two different times / lighting** · include both hands if you want both to work ·
the more variety, the better. You can run the command again later; it adds to existing images.
Want more images? `python collect_data.py --samples 400`

### STEP 2: Train the model (2–10 minutes)
```
python train_model.py
```
You will see epochs counting. At the end: `TEST ACCURACY: xx.xx%` and the files
`models/sign_model.keras`, `confusion_matrix.png`, `training_curves.png`, etc. are created
(click them in VS Code's Explorer to view; use them in your report).
If accuracy is low (<85%), collect more varied images for the signs that get confused (see the confusion matrix) and train again.

### STEP 3: Try the desktop real-time version
```
python realtime_desktop.py
```
Click the camera window, show signs in the green box. Hold each sign for about half a second; the word appears in the sentence.
`SPACE` speaks (needs `pip install pyttsx3`), `B` deletes last word, `C` clears, `Q` quits.

### STEP 4: Launch the Streamlit web app 🚀
```
streamlit run app.py
```
Your browser opens `http://localhost:8501` (if not, copy that address into Chrome).
(If it asks for your email the first time, just press **Enter**.)

How to use it:
1. Left sidebar → choose **Output language** (e.g. Hindi).
2. On the **Translator** tab → switch **▶ Start camera** on → allow nothing extra (it uses the laptop camera directly).
3. Show signs in the green box → words appear in the sentence box and are translated live.
4. Click **🔊 Speak sentence** in the sidebar → you hear it in the chosen language (internet needed for translation and voice).
5. **Model performance** tab shows accuracy, per-sign scores, learning curves and confusion matrix (great for your presentation).
6. Switch **Camera mode → Snapshot** to use it by taking a photo (this mode also works on phones and online hosting).

To stop: click the terminal and press **Ctrl + C**.

---

## PART C: Troubleshooting

| Problem | Fix |
|---|---|
| `'py' is not recognized` | Re-install Python and tick **Add python.exe to PATH**; restart VS Code. |
| `running scripts is disabled` (PowerShell) | You are in PowerShell. Switch to Command Prompt (step A4), or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and press Y. |
| `No matching distribution found for tensorflow` | You are on Python 3.14. Delete the `.venv` folder and redo A5 with `py -3.13`. |
| pip error mentioning **long path** / `WinError 206` | Move the project to `C:\p\sign` and redo A5–A6; or enable Windows long paths. |
| `DLL load failed` when importing tensorflow | Install **Microsoft Visual C++ Redistributable (x64)** from Microsoft's site, then retry. |
| Camera not opening / black screen | Close Zoom/Teams/Camera app; in `config.py` change `CAMERA_INDEX = 0` to `1`; check Windows Settings → Privacy → Camera is allowed for desktop apps. |
| Keys do nothing | Click on the camera window first (it needs focus). |
| Wrong/jumping predictions | More data, plainer background, better light; raise "Confidence needed" in the app; keep the hand fully inside the green box. |
| "Model not found" | Do STEP 2 first. |
| Hindi voice/translation fails | Needs internet. |

**Mac/Linux:** use `python3 -m venv .venv` and `source .venv/bin/activate` instead; everything else is identical.

---

## PART D: Putting it online (optional)
The Streamlit **Community Cloud** servers have no webcam, so use **Snapshot mode** there. Steps: push the
project (including `models/`) to GitHub, replace `opencv-python` with `opencv-python-headless` in
`requirements.txt`, deploy at share.streamlit.io, and under *Advanced settings* choose **Python 3.13**.
For the college demo, running on your laptop (Step 4) is the most reliable.

---

## PART E: For your report & viva

**Honest scope (say this proudly, it shows understanding):** this version recognises *static hand poses*
and maps them to words, with a camera-region + CNN approach. Full sign languages (ASL/ISL) also use
motion, both hands and facial expression.

**Future scope:** MediaPipe hand landmarks + LSTM for moving signs, two-hand support, Indian Sign Language
dataset, transformer-based sentence generation, mobile app.

**Likely viva questions**
1. *Why a CNN?* It learns visual features (edges → finger shapes) directly from pixels.
2. *Why a NOTHING class?* Otherwise the model must always pick a sign, even when no hand is shown.
3. *What does the stabiliser do?* Accepts a sign only if it wins ≥80% of the last 12 frames, removing flicker and duplicates.
4. *Why augmentation?* Random rotation, zoom, shift and contrast make the model robust to small changes.
5. *How did you evaluate?* 70/15/15 train/validation/test split, accuracy, precision/recall/F1 and a confusion matrix.
6. *What are the limitations?* Lighting/background sensitivity, static signs only, single hand.

## Project structure
```
sign_speech_translator/
├── app.py                # Streamlit web app
├── collect_data.py       # Step 1: webcam data collection
├── train_model.py        # Step 2: train + evaluate CNN
├── realtime_desktop.py   # Step 3: OpenCV real-time demo
├── check_setup.py        # verifies installation + camera
├── config.py             # signs, paths, languages (edit here)
├── utils.py              # camera, preprocessing, predictor, stabiliser
├── requirements.txt
├── data/                 # your images + dataset_index.csv
└── models/               # trained model + reports
```
**Adding your own sign:** add a line to `SIGNS` in `config.py`, collect images, retrain. That's it.
