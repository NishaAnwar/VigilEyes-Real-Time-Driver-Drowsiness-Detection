import cv2
import numpy as np
from scipy.spatial import distance
from mediapipe.tasks.python.vision import face_landmarker
from mediapipe.tasks import python
from mediapipe.tasks.python.vision.core import image as mp_image_module
import threading
import winsound

# ======================
# PARAMETERS
# ======================
EAR_THRESHOLD = 0.2
CONSEC_FRAMES = 20
counter = 0

# ======================
# EAR FUNCTION
# ======================
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ======================
# EYE LANDMARK INDICES
# ======================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ======================
# CAMERA SETUP
# ======================
cap = cv2.VideoCapture(0)

# ======================
# SHARED FRAME FOR DISPLAY
# ======================
display_frame = None
lock = threading.Lock()

# ======================
# FUNCTION TO PLAY BEEP
# ======================
def play_beep():
    winsound.Beep(2500, 500)  # Frequency 2500 Hz, duration 500ms

# ======================
# CALLBACK FUNCTION
# ======================
def callback(result, output_image, timestamp_ms):
    global display_frame, counter

    frame = output_image.numpy_view()[:, :, ::-1].copy()  # RGB -> BGR

    if result.face_landmarks:
        face = result.face_landmarks[0]
        h, w, _ = frame.shape
        left_eye, right_eye = [], []

        for idx in LEFT_EYE:
            x = int(face[idx].x * w)
            y = int(face[idx].y * h)
            left_eye.append((x, y))
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        for idx in RIGHT_EYE:
            x = int(face[idx].x * w)
            y = int(face[idx].y * h)
            right_eye.append((x, y))
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # EAR
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        cv2.putText(frame, f"EAR: {ear:.2f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Drowsiness detection
        if ear < EAR_THRESHOLD:
            counter += 1
            if counter >= CONSEC_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!", (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                # Beep without blocking main thread
                threading.Thread(target=play_beep, daemon=True).start()
        else:
            counter = 0

    # Save frame for display in main thread
    with lock:
        display_frame = frame

# ======================
# FACE LANDMARKER OPTIONS
# ======================
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = face_landmarker.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=face_landmarker.FaceLandmarkerOptions.running_mode.LIVE_STREAM,
    min_tracking_confidence=0.5,
    result_callback=callback
)

landmarker = face_landmarker.FaceLandmarker.create_from_options(options)

# ======================
# MAIN LOOP
# ======================
frame_timestamp = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp_image_module.Image(
        image_format=mp_image_module.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Send frame to landmarker asynchronously
    landmarker.detect_async(mp_image, frame_timestamp)
    frame_timestamp += 1

    # Show latest processed frame
    with lock:
        if display_frame is not None:
            cv2.imshow("Driver Drowsiness Detection", display_frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
