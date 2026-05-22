import os
import sys
import threading
from collections import Counter, deque
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


ROOT_DIR = Path(__file__).resolve().parents[1]
BOTSIGNER_DIR = ROOT_DIR / "BotSigner"
if str(BOTSIGNER_DIR) not in sys.path:
    sys.path.insert(0, str(BOTSIGNER_DIR))

_IMPORT_CWD = Path.cwd()
os.chdir(BOTSIGNER_DIR)
try:
    from engine.model import predict_top_sign, rows_to_landmark_tensor
finally:
    os.chdir(_IMPORT_CWD)


mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

WINDOW_FRAMES = 64
MIN_WINDOW_FRAMES = 24
PREDICT_EVERY_N_FRAMES = 6
CONFIDENCE_THRESHOLD = float(os.getenv("WORD_CONFIDENCE_THRESHOLD", "0.45"))
STABLE_WINDOW = 5
STABLE_MIN_VOTES = 3
SPEAK_OUTPUT = os.getenv("WORD_SPEAK_OUTPUT", "1").lower() in {"1", "true", "yes", "on"}


class SpeechWorker:
    def __init__(self):
        self.enabled = pyttsx3 is not None and SPEAK_OUTPUT
        self._lock = threading.Lock()
        self._engine = None
        if self.enabled:
            try:
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", 155)
            except Exception:
                self.enabled = False

    def speak(self, text):
        if not self.enabled or not text:
            return

        def run():
            with self._lock:
                self._engine.say(text.replace("_", " "))
                self._engine.runAndWait()

        threading.Thread(target=run, daemon=True).start()


def extract_landmarks(result, frame_shape, frame_index):
    height, width = frame_shape[:2]
    fy = height / max(width, 1)
    data = []

    def append_missing(kind, count):
        for i in range(count):
            data.append({
                "type": kind,
                "landmark_index": i,
                "x": np.nan,
                "y": np.nan,
                "z": np.nan,
                "frame": frame_index,
            })

    def append_landmarks(kind, landmarks, count, scale_y=True):
        if landmarks is None:
            append_missing(kind, count)
            return

        for i in range(count):
            point = landmarks.landmark[i]
            data.append({
                "type": kind,
                "landmark_index": i,
                "x": point.x,
                "y": point.y * fy if scale_y else point.y,
                "z": point.z,
                "frame": frame_index,
            })

    append_landmarks("face", result.face_landmarks, 468)
    append_landmarks("left_hand", result.left_hand_landmarks, 21)
    append_landmarks("pose", result.pose_landmarks, 33)
    append_landmarks("right_hand", result.right_hand_landmarks, 21)
    return pd.DataFrame(data)


def draw_landmarks(image, result):
    if result.face_landmarks:
        mp_drawing.draw_landmarks(image, result.face_landmarks, landmark_drawing_spec=None)
    if result.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, result.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if result.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, result.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if result.pose_landmarks:
        mp_drawing.draw_landmarks(image, result.pose_landmarks, mp_holistic.POSE_CONNECTIONS)


def stable_prediction(prediction_history):
    valid = [label for label in prediction_history if label]
    if len(valid) < STABLE_MIN_VOTES:
        return None

    label, votes = Counter(valid).most_common(1)[0]
    if votes >= STABLE_MIN_VOTES:
        return label
    return None


def run():
    previous_cwd = Path.cwd()
    os.chdir(BOTSIGNER_DIR)
    speech = SpeechWorker()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    recent_frames = deque(maxlen=WINDOW_FRAMES)
    prediction_history = deque(maxlen=STABLE_WINDOW)
    transcript = []
    last_spoken = None
    frame_index = 0
    live_label = "waiting"
    live_confidence = 0.0
    top_line = ""

    try:
        with mp_holistic.Holistic(
            model_complexity=0,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False
                result = holistic.process(image_rgb)

                frame_df = extract_landmarks(result, frame.shape, frame_index)
                has_hand = result.left_hand_landmarks is not None or result.right_hand_landmarks is not None
                if has_hand:
                    recent_frames.append(frame_df)
                else:
                    prediction_history.append(None)

                if (
                    len(recent_frames) >= MIN_WINDOW_FRAMES
                    and frame_index % PREDICT_EVERY_N_FRAMES == 0
                ):
                    merged = pd.concat(list(recent_frames), ignore_index=True)
                    try:
                        data = rows_to_landmark_tensor(merged)
                        label, confidence, alternatives = predict_top_sign(data, top_k=5)
                        live_label = label
                        live_confidence = confidence
                        top_line = ", ".join(
                            f"{name.replace('_', ' ')} {score:.2f}"
                            for name, score in alternatives[:3]
                        )
                        prediction_history.append(label if confidence >= CONFIDENCE_THRESHOLD else None)
                    except Exception as exc:
                        top_line = f"Prediction error: {exc}"
                        prediction_history.append(None)

                    stable_label = stable_prediction(prediction_history)
                    if stable_label and stable_label != last_spoken:
                        transcript.append(stable_label.replace("_", " "))
                        transcript = transcript[-8:]
                        last_spoken = stable_label
                        speech.speak(stable_label)

                annotated = frame.copy()
                draw_landmarks(annotated, result)
                cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 88), (20, 20, 20), -1)
                cv2.putText(
                    annotated,
                    f"Word: {live_label.replace('_', ' ')} ({live_confidence:.2f})",
                    (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 120),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated,
                    "Sentence: " + " ".join(transcript[-5:]),
                    (18, 64),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                blackboard = np.zeros((annotated.shape[0], 480, 3), dtype=np.uint8)
                cv2.putText(blackboard, "Top candidates", (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(blackboard, top_line[:56], (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 180, 180), 2)
                cv2.putText(blackboard, "Press q to quit", (12, blackboard.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 140, 140), 2)
                output = np.hstack((annotated, blackboard))
                cv2.imshow("BotSigner word recognition", output)

                frame_index += 1
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        os.chdir(previous_cwd)


if __name__ == "__main__":
    run()
