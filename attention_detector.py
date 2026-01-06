"""
CES Attention Detector - Simple MediaPipe Demo
Raspberry Pi friendly - uses lightweight Face Detection (not Face Mesh)
"""

import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------- CONFIG ----------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
ATTENTION_ZONE_RATIO = 0.4  # center 40% of screen
DISTRACTION_THRESHOLD = 2.0  # seconds before marked distracted

# Phone detection config
PHONE_MODEL_PATH = "efficientdet_lite0.tflite"
PHONE_DETECTION_CONFIDENCE = 0.4
PHONE_CLASS_NAME = "cell phone"

# ---------- COLORS (BGR) ----------
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
ORANGE = (0, 165, 255)

# ---------- SETUP MEDIAPIPE ----------
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(
    model_selection=0,  # 0 = short-range (faster), 1 = full-range
    min_detection_confidence=0.5
)

# Setup Object Detector for phone detection
base_options = python.BaseOptions(model_asset_path=PHONE_MODEL_PATH)
detector_options = vision.ObjectDetectorOptions(
    base_options=base_options,
    score_threshold=PHONE_DETECTION_CONFIDENCE,
    max_results=5
)
phone_detector = vision.ObjectDetector.create_from_options(detector_options)

# ---------- SETUP CAMERA ----------
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("ERROR: Cannot open camera")
    exit(1)

# ---------- STATE ----------
distraction_start_time = None
is_distracted = False
phone_distraction_start_time = None
is_phone_distracted = False

# ---------- HELPER FUNCTIONS ----------

def get_attention_zone(frame_w, frame_h):
    """Returns (x1, y1, x2, y2) for the center attention zone"""
    margin_x = int(frame_w * (1 - ATTENTION_ZONE_RATIO) / 2)
    margin_y = int(frame_h * (1 - ATTENTION_ZONE_RATIO) / 2)
    return (margin_x, margin_y, frame_w - margin_x, frame_h - margin_y)


def get_nose_position(detection, frame_w, frame_h):
    """Extract nose tip position from face detection"""
    # Keypoint 2 is the nose tip in MediaPipe Face Detection
    nose = detection.location_data.relative_keypoints[2]
    x = int(nose.x * frame_w)
    y = int(nose.y * frame_h)
    return (x, y)


def is_in_zone(point, zone):
    """Check if point is inside the attention zone"""
    x, y = point
    x1, y1, x2, y2 = zone
    return x1 <= x <= x2 and y1 <= y <= y2


def detect_phone(frame):
    """
    Detect cell phone in frame using MediaPipe Object Detector.
    Returns: (found, bbox) where bbox is (x1, y1, x2, y2) or None
    """
    # Convert BGR to RGB and create MediaPipe Image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Run detection
    detection_result = phone_detector.detect(mp_image)

    # Look for cell phone in results
    for detection in detection_result.detections:
        category = detection.categories[0]
        if category.category_name == PHONE_CLASS_NAME:
            # Get bounding box
            bbox = detection.bounding_box
            x1 = int(bbox.origin_x)
            y1 = int(bbox.origin_y)
            x2 = int(bbox.origin_x + bbox.width)
            y2 = int(bbox.origin_y + bbox.height)
            return True, (x1, y1, x2, y2)

    return False, None


def is_looking_at_phone(nose_pos, phone_bbox, frame_w, frame_h):
    """
    Determine if user appears to be looking at the phone.
    Returns True if nose is outside attention zone and turned toward phone.
    """
    if nose_pos is None or phone_bbox is None:
        return False

    nose_x, nose_y = nose_pos
    phone_x1, phone_y1, phone_x2, phone_y2 = phone_bbox
    phone_center_x = (phone_x1 + phone_x2) // 2

    # Get attention zone to check if looking away from center
    zone = get_attention_zone(frame_w, frame_h)

    # User must be looking outside attention zone
    if is_in_zone(nose_pos, zone):
        return False

    # Check if nose is turned toward the phone's horizontal region
    margin = frame_w * 0.15  # 15% margin

    # Phone is on the left side of frame
    if phone_center_x < frame_w // 2:
        return nose_x < (frame_w // 2 + margin)
    # Phone is on the right side of frame
    else:
        return nose_x > (frame_w // 2 - margin)


def draw_overlay(frame, status, elapsed_time, nose_pos, zone, phone_bbox=None):
    """Draw UI elements on frame"""
    h, w = frame.shape[:2]

    # Draw attention zone (semi-transparent rectangle)
    overlay = frame.copy()
    x1, y1, x2, y2 = zone
    cv2.rectangle(overlay, (x1, y1), (x2, y2), YELLOW, 2)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Draw phone bounding box if detected
    if phone_bbox:
        px1, py1, px2, py2 = phone_bbox
        cv2.rectangle(frame, (px1, py1), (px2, py2), ORANGE, 2)
        cv2.putText(frame, "PHONE", (px1, py1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ORANGE, 2)

    # Draw nose position marker
    if nose_pos:
        cv2.circle(frame, nose_pos, 8, WHITE, -1)
        marker_color = GREEN if status == "ATTENTIVE" else RED
        if status == "PHONE_DISTRACTED":
            marker_color = ORANGE
        cv2.circle(frame, nose_pos, 10, marker_color, 2)

    # Draw status text
    font = cv2.FONT_HERSHEY_SIMPLEX
    if status == "ATTENTIVE":
        color = GREEN
        text = "ATTENTIVE"
    elif status == "PHONE_DISTRACTED":
        color = ORANGE
        text = f"LOOKING AT PHONE ({elapsed_time:.1f}s)"
    elif status == "DISTRACTED":
        color = RED
        text = f"DISTRACTED ({elapsed_time:.1f}s)"
    else:  # NO FACE
        color = YELLOW
        text = "Looking for face..."

    # Big status text at top center
    text_size = cv2.getTextSize(text, font, 1.2, 3)[0]
    text_x = (w - text_size[0]) // 2
    cv2.putText(frame, text, (text_x, 50), font, 1.2, color, 3)

    # Show phone indicator at bottom if phone detected
    if phone_bbox:
        cv2.putText(frame, "[Phone Detected]", (w - 180, h - 35),
                    font, 0.5, ORANGE, 1)

    # Instructions at bottom
    cv2.putText(frame, "Press 'q' to quit", (10, h - 10), font, 0.5, WHITE, 1)

    return frame


# ---------- MAIN LOOP ----------
print("Starting Attention Detector...")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read frame")
        break

    # Flip horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # Get attention zone
    zone = get_attention_zone(w, h)

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)

    # Detect phone in frame
    phone_found, phone_bbox = detect_phone(frame)

    # Default values
    status = "NO_FACE"
    elapsed = 0.0
    nose_pos = None

    # Check if face detected
    if results.detections and len(results.detections) > 0:
        # Use first detected face
        detection = results.detections[0]
        nose_pos = get_nose_position(detection, w, h)

        # Check if in attention zone
        if is_in_zone(nose_pos, zone):
            # User is paying attention - reset all distraction timers
            distraction_start_time = None
            is_distracted = False
            phone_distraction_start_time = None
            is_phone_distracted = False
            status = "ATTENTIVE"
        else:
            # User looking away - check if looking at phone
            if phone_found and is_looking_at_phone(nose_pos, phone_bbox, w, h):
                # Looking at phone
                if phone_distraction_start_time is None:
                    phone_distraction_start_time = time.time()

                elapsed = time.time() - phone_distraction_start_time

                if elapsed >= DISTRACTION_THRESHOLD:
                    status = "PHONE_DISTRACTED"
                    is_phone_distracted = True
                else:
                    status = "ATTENTIVE"  # Grace period

                # Reset regular distraction timer
                distraction_start_time = None
                is_distracted = False
            else:
                # Regular distraction (no phone or not looking at phone)
                phone_distraction_start_time = None
                is_phone_distracted = False

                if distraction_start_time is None:
                    distraction_start_time = time.time()

                elapsed = time.time() - distraction_start_time

                if elapsed >= DISTRACTION_THRESHOLD:
                    status = "DISTRACTED"
                    is_distracted = True
                else:
                    # Grace period - still show as attentive
                    status = "ATTENTIVE"
    else:
        # No face detected - keep last state but show warning
        status = "NO_FACE"

    # Draw everything
    frame = draw_overlay(frame, status, elapsed, nose_pos, zone, phone_bbox)

    # Show frame
    cv2.imshow("Attention Detector", frame)

    # Check for quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # q or ESC
        break

# ---------- CLEANUP ----------
print("Shutting down...")
cap.release()
cv2.destroyAllWindows()
face_detector.close()
phone_detector.close()
print("Done!")
