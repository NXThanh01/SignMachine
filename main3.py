
import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import textwrap

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "./hand_gesture_model_main_DrHeHoIcTh.pkl"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

MAX_CAMERA_INDEX = 10

# Gesture append logic
HOLD_TIME = 0.35

# Message
message_words = []

# ==========================================
# LOAD ML MODEL
# ==========================================

print("\n[INFO] Loading ML model...")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("[INFO] Model loaded successfully!")

EXPECTED_FEATURES = getattr(model, "n_features_in_", 42)

if EXPECTED_FEATURES != 42:
    raise ValueError(
        f"Expected 42 features, got {EXPECTED_FEATURES}"
    )

# ==========================================
# CAMERA DETECTION
# ==========================================

def open_camera(index):

    # Raspberry Pi Linux: try V4L2 first
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        return cap

    cap.release()
    return None


def detect_cameras():

    print("\n[INFO] Scanning available cameras...")

    available_cameras = []

    for index in range(MAX_CAMERA_INDEX):

        cap = open_camera(index)

        if cap is not None:

            success, frame = cap.read()

            if success and frame is not None:
                available_cameras.append(index)
                print(f"[FOUND] Camera index: {index}")

            cap.release()

    return available_cameras


def select_camera():

    available = detect_cameras()

    if not available:
        raise RuntimeError("No available cameras found!")

    print("\n========== CAMERA SELECTION ==========")

    for index in available:
        print(f"  [{index}] Camera {index}")

    print("======================================")

    while True:

        try:
            selected = int(input("\nSelect camera index: "))

            if selected in available:
                print(f"\n[INFO] Selected camera: {selected}")
                return selected

            print("[ERROR] Invalid camera index!")

        except ValueError:
            print("[ERROR] Please enter a number!")


# ==========================================
# INITIALIZE MEDIAPIPE
# ==========================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ==========================================
# LANDMARK EXTRACTION
# ==========================================

def extract_landmarks(hand_landmarks):

    landmarks = []

    for point in hand_landmarks.landmark:

        landmarks.extend([
            point.x,
            point.y
        ])

    return np.array(
        landmarks,
        dtype=np.float32
    ).reshape(1, -1)


# ==========================================
# MESSAGE MANAGEMENT
# ==========================================

def update_message(prediction):

    message_words.append(prediction)

    print(f"[MESSAGE] {' '.join(message_words)}")


def delete_last_word():

    if message_words:
        deleted = message_words.pop()
        print(f"[MESSAGE] Deleted: {deleted}")

    else:
        print("[MESSAGE] Nothing to delete!")


def get_message():

    return " ".join(message_words)


# ==========================================
# MESSAGE RENDERING
# ==========================================

def wrap_message(message, max_chars):

    if not message:
        return ["Waiting for gesture..."]

    return textwrap.wrap(
        message,
        width=max_chars,
        break_long_words=True,
        break_on_hyphens=False
    )


def draw_message_window(message):

    window = np.zeros((300, 900, 3), dtype=np.uint8)

    cv2.putText(
        window,
        "SIGN MACHINE - MESSAGE",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 255),
        2
    )

    lines = wrap_message(message, 48)

    y = 95

    for line in lines:

        if y > 260:
            break

        cv2.putText(
            window,
            line,
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

        y += 40

    cv2.putText(
        window,
        "P: Delete last word     Q: Quit",
        (25, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1
    )

    return window


def draw_camera_message(frame, message):

    height, width, _ = frame.shape

    panel_height = 105

    # Dark panel at the bottom
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, height - panel_height),
        (width, height),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.85,
        frame,
        0.15,
        0,
        frame
    )

    cv2.putText(
        frame,
        "MESSAGE:",
        (10, height - 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 200, 255),
        2
    )

    lines = wrap_message(message, 65)

    y = height - 43

    # Display latest lines
    for line in lines[-2:]:

        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        y += 25


# ==========================================
# MAIN APPLICATION
# ==========================================

cap = None

try:

    # Camera selection BEFORE opening main camera
    camera_index = select_camera()

    cap = open_camera(camera_index)

    if cap is None:
        raise RuntimeError("Cannot open selected camera!")

    print("\n[INFO] Camera started!")
    print("[INFO] Press P to delete last word.")
    print("[INFO] Press Q to quit.")

    # Create two windows
    cv2.namedWindow(
        "Sign Machine - Camera",
        cv2.WINDOW_NORMAL
    )

    cv2.namedWindow(
        "Sign Machine - Message",
        cv2.WINDOW_NORMAL
    )

    # ======================================
    # APPEND STATE
    # ======================================

    candidate_label = None
    candidate_start_time = 0

    committed_label = None

    previous_time = time.time()

    # ======================================
    # MAIN LOOP
    # ======================================

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("[WARNING] Cannot read camera frame!")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        prediction_text = "No hand detected"

        current_prediction = None

        # ==================================
        # HAND DETECTION
        # ==================================

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            X = extract_landmarks(hand_landmarks)

            # ML prediction
            prediction = model.predict(X)[0]

            current_prediction = str(prediction)

            prediction_text = current_prediction

            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        # ==================================
        # GESTURE APPEND LOGIC (0.35s)
        # ==================================

        current_time = time.time()

        if current_prediction is not None:

            if current_prediction != candidate_label:

                candidate_label = current_prediction
                candidate_start_time = current_time

            elapsed = current_time - candidate_start_time

            if (
                elapsed >= HOLD_TIME
                and current_prediction != committed_label
            ):

                update_message(current_prediction)

                committed_label = current_prediction

        else:

            # Hand released
            candidate_label = None
            candidate_start_time = 0
            committed_label = None

        # ==================================
        # FPS
        # ==================================

        fps = 1.0 / max(
            current_time - previous_time,
            0.000001
        )

        previous_time = current_time

        # ==================================
        # CAMERA WINDOW
        # ==================================

        cv2.putText(
            frame,
            f"Gesture: {prediction_text}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        message = get_message()

        draw_camera_message(frame, message)

        # ==================================
        # MESSAGE WINDOW
        # ==================================

        message_frame = draw_message_window(message)

        # Display both windows
        cv2.imshow(
            "Sign Machine - Camera",
            frame
        )

        cv2.imshow(
            "Sign Machine - Message",
            message_frame
        )

        # ==================================
        # KEYBOARD CONTROLS
        # ==================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key in (ord("p"), ord("P")):
            delete_last_word()

finally:

    # ======================================
    # CLEANUP
    # ======================================

    if cap is not None:
        cap.release()

    hands.close()

    cv2.destroyAllWindows()

    print("\n[INFO] Application closed.")
