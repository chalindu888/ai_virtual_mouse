"""AI Virtual Mouse: control the cursor with your hand through a webcam.

Gestures (only one is active in any frame):
- MOVE:        point with your index finger.
- LEFT CLICK:  pinch thumb and index finger.
- RIGHT CLICK: pinch thumb and middle finger.
- SCROLL:      extend index and middle fingers, held together, with ring and
               little fingers folded. Move the hand up or down to scroll.

Press 'q' in the video window to quit.
Emergency stop: push the physical mouse into any screen corner (PyAutoGUI fail-safe).

Requirements:
    pip install opencv-python mediapipe pyautogui huggingface_hub
"""

import math
import sys
import time

import cv2
import mediapipe as mp
import pyautogui
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Configuration (all distances are in camera pixels, all times in seconds)
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0

# --- Cursor movement ---
# Border around the frame. The area inside it maps to the whole screen, so you
# can reach screen edges without leaving the camera view.
margin = 100
# 1 = no smoothing, higher = smoother but slower to respond.
smoothening = 5

# --- Left click (thumb + index) ---
click_threshold = 35        # pinch distance that counts as a click
click_cooldown = 0.5        # minimum time between two left clicks

# --- Right click (thumb + middle) ---
right_click_threshold = 35  # pinch distance that counts as a right click
right_click_cooldown = 0.8  # minimum time between two right clicks

# --- Shared pinch settings ---
# A pinch ends only when the distance exceeds threshold * this value. The gap
# stops a distance hovering around the threshold from clicking repeatedly.
PINCH_RELEASE_FACTOR = 1.3
# Frames a pinch must be held before it clicks (filters out tracking glitches).
PINCH_CONFIRM_FRAMES = 2
# If both pinches are detected and their distances (relative to their
# thresholds) differ by less than this, the gesture is ambiguous: do nothing.
PINCH_AMBIGUITY = 0.15

# --- Scroll (index + middle together) ---
scroll_finger_distance = 45  # max gap between index and middle tips
SCROLL_ACTIVATION_FRAMES = 3  # frames the pose must be held before scrolling
scroll_threshold = 15        # vertical movement needed for one scroll step
scroll_cooldown = 0.05       # minimum time between two scroll steps
# Size of one scroll step. Windows measures the wheel in units of 120 per
# notch; macOS and Linux use small numbers.
scroll_amount = 120 if sys.platform == "win32" else 3

# A finger is "extended" if its tip is this much farther from the wrist than
# its middle joint is.
EXTENDED_RATIO = 1.15

# How long click / scroll messages stay on screen.
click_message_duration = 0.4
scroll_message_duration = 0.2

MODEL_REPO = "litert-community/MediaPipe-HandLandmarker-Full"
MODEL_FILE = "hand_landmarker.task"

# Hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

# Colors (BGR)
PURPLE = (255, 0, 255)
BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)

WINDOW_NAME = "AI Virtual Mouse (press 'q' to quit)"

# Move the physical mouse to a screen corner to abort the program.
pyautogui.FAILSAFE = True


def get_model_path():
    """Return the local path of the model, downloading it only if not cached."""
    try:
        # Use the cached copy without touching the network.
        return hf_hub_download(MODEL_REPO, MODEL_FILE, local_files_only=True)
    except Exception:
        print(f"Downloading {MODEL_FILE} from {MODEL_REPO} ...")
        return hf_hub_download(MODEL_REPO, MODEL_FILE)


def create_detector(model_path):
    """Create a MediaPipe Hand Landmarker for video input (one hand)."""
    # Pass the model as bytes: MediaPipe can fail to open file paths that
    # contain non-ASCII characters (common in Windows user folders).
    with open(model_path, "rb") as f:
        model_data = f.read()

    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=model_data),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


def map_range(value, in_min, in_max, out_min, out_max):
    """Linearly map value from one range to another, clamped to the output."""
    ratio = (value - in_min) / (in_max - in_min)
    ratio = min(max(ratio, 0.0), 1.0)
    return out_min + ratio * (out_max - out_min)


def distance(a, b):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def is_extended(points, tip, pip):
    """True if the finger is straight. Works even when the hand is tilted."""
    wrist = points[WRIST]
    return distance(points[tip], wrist) > distance(points[pip], wrist) * EXTENDED_RATIO


class GestureController:
    """Turns hand landmarks into mouse actions, one gesture at a time."""

    def __init__(self, screen_size):
        self.screen_w, self.screen_h = screen_size
        self.last_left_click = float("-inf")
        self.last_right_click = float("-inf")
        self.last_scroll = float("-inf")
        self.message = ""
        self.message_color = WHITE
        self.message_until = 0.0
        self.reset()

    def reset(self):
        """Forget the current gesture (called when the hand leaves the view)."""
        self.pinch = None             # "LEFT" / "RIGHT" while a pinch is held
        self.pinch_frames = 0
        self.pinch_clicked = False    # each pinch clicks only once
        self.scroll_frames = 0
        self.scroll_anchor_y = None
        # Smoothing resumes from wherever the cursor currently is.
        self.cursor_x, self.cursor_y = pyautogui.position()

    def update(self, points, frame_size, now):
        """Process one frame and return the active mode.

        Priority: held pinch > new pinch > scroll > move. Each branch returns
        immediately, so two actions can never fire in the same frame.
        """
        # 1. A pinch in progress blocks everything else until it is released.
        if self.pinch is not None:
            if self._pinch_released(points):
                self.pinch = None
                return "MOVE"  # cursor starts moving again on the next frame
            return self._handle_pinch(now)

        scroll_pose = self._is_scroll_pose(points)

        # 2. New pinch. The cursor freezes so the click lands where you aimed.
        pinch = None if scroll_pose else self._detect_pinch(points)
        if pinch == "AMBIGUOUS":
            self._stop_scroll()
            return "HOLD"
        if pinch is not None:
            self._stop_scroll()
            self.pinch = pinch
            self.pinch_frames = 0
            self.pinch_clicked = False
            return self._handle_pinch(now)

        # 3. Scroll pose. The cursor stays still while scrolling.
        if scroll_pose:
            return self._handle_scroll(points, now)

        # 4. Otherwise move the cursor.
        self._stop_scroll()
        self._move_cursor(points[INDEX_TIP], frame_size)
        return "MOVE"

    # --- Cursor ------------------------------------------------------------
    def _move_cursor(self, index_tip, frame_size):
        frame_w, frame_h = frame_size
        # Keep the margin valid even for very small camera resolutions.
        pad = min(margin, frame_w // 3, frame_h // 3)

        # Stay 1 px inside the screen so hand tracking never lands on a corner
        # and triggers the fail-safe by itself.
        target_x = map_range(index_tip[0], pad, frame_w - pad, 1, self.screen_w - 2)
        target_y = map_range(index_tip[1], pad, frame_h - pad, 1, self.screen_h - 2)

        # Move only a fraction of the way each frame to reduce jitter.
        factor = max(smoothening, 1)
        self.cursor_x += (target_x - self.cursor_x) / factor
        self.cursor_y += (target_y - self.cursor_y) / factor
        pyautogui.moveTo(int(self.cursor_x), int(self.cursor_y), _pause=False)

    # --- Left / right click ------------------------------------------------
    def _detect_pinch(self, points):
        """Return "LEFT", "RIGHT", "AMBIGUOUS" or None."""
        thumb = points[THUMB_TIP]
        # Distances relative to their thresholds: below 1.0 means pinching.
        left = distance(thumb, points[INDEX_TIP]) / click_threshold
        right = distance(thumb, points[MIDDLE_TIP]) / right_click_threshold

        if left >= 1 and right >= 1:
            return None
        if abs(left - right) < PINCH_AMBIGUITY:
            return "AMBIGUOUS"
        return "LEFT" if left < right else "RIGHT"

    def _pinch_released(self, points):
        if self.pinch == "LEFT":
            tip, threshold = INDEX_TIP, click_threshold
        else:
            tip, threshold = MIDDLE_TIP, right_click_threshold
        return distance(points[THUMB_TIP], points[tip]) > threshold * PINCH_RELEASE_FACTOR

    def _handle_pinch(self, now):
        """Click once the pinch is confirmed and the cooldown has passed."""
        self.pinch_frames += 1
        confirmed = self.pinch_frames >= PINCH_CONFIRM_FRAMES

        if confirmed and not self.pinch_clicked:
            if self.pinch == "LEFT" and now - self.last_left_click >= click_cooldown:
                pyautogui.click(_pause=False)
                self.last_left_click = now
                self.pinch_clicked = True
                self._show("LEFT CLICK", GREEN, now + click_message_duration)
            elif (self.pinch == "RIGHT"
                  and now - self.last_right_click >= right_click_cooldown):
                pyautogui.rightClick(_pause=False)
                self.last_right_click = now
                self.pinch_clicked = True
                self._show("RIGHT CLICK", RED, now + click_message_duration)

        return f"{self.pinch} PINCH"

    # --- Scroll ------------------------------------------------------------
    def _is_scroll_pose(self, points):
        """Index + middle up and together, ring + little folded, thumb away."""
        thumb = points[THUMB_TIP]
        return (
            is_extended(points, INDEX_TIP, INDEX_PIP)
            and is_extended(points, MIDDLE_TIP, MIDDLE_PIP)
            and not is_extended(points, RING_TIP, RING_PIP)
            and not is_extended(points, PINKY_TIP, PINKY_PIP)
            and distance(points[INDEX_TIP], points[MIDDLE_TIP]) < scroll_finger_distance
            and distance(thumb, points[INDEX_TIP]) > click_threshold * PINCH_RELEASE_FACTOR
            and distance(thumb, points[MIDDLE_TIP])
            > right_click_threshold * PINCH_RELEASE_FACTOR
        )

    def _handle_scroll(self, points, now):
        """Scroll by how far the two fingertips moved since the last step."""
        self.scroll_frames += 1
        if self.scroll_frames < SCROLL_ACTIVATION_FRAMES:
            return "SCROLL"

        y = (points[INDEX_TIP][1] + points[MIDDLE_TIP][1]) / 2
        if self.scroll_anchor_y is None:
            self.scroll_anchor_y = y
            return "SCROLL"

        moved_up = self.scroll_anchor_y - y  # image y grows downwards
        if abs(moved_up) >= scroll_threshold and now - self.last_scroll >= scroll_cooldown:
            # Faster hand movement gives more steps.
            steps = int(moved_up / scroll_threshold)
            pyautogui.scroll(steps * scroll_amount, _pause=False)
            self.last_scroll = now
            self.scroll_anchor_y = y
            text = "SCROLL UP" if steps > 0 else "SCROLL DOWN"
            self._show(text, YELLOW, now + scroll_message_duration)

        return "SCROLL"

    def _stop_scroll(self):
        self.scroll_frames = 0
        self.scroll_anchor_y = None

    # --- Feedback ------------------------------------------------------------
    def _show(self, text, color, until):
        self.message, self.message_color, self.message_until = text, color, until


def draw_feedback(frame, points, mode, controller, now):
    """Draw fingertip markers, gesture lines and status text."""
    thumb = points[THUMB_TIP]
    index = points[INDEX_TIP]
    middle = points[MIDDLE_TIP]

    # Fingertip markers
    cv2.circle(frame, thumb, 10, BLUE, cv2.FILLED)
    cv2.circle(frame, index, 10, PURPLE, cv2.FILLED)
    cv2.circle(frame, middle, 10, ORANGE, cv2.FILLED)

    # Highlight the fingers involved in the active gesture
    if mode == "SCROLL":
        cv2.line(frame, index, middle, YELLOW, 4)
        cv2.circle(frame, index, 15, YELLOW, 3)
        cv2.circle(frame, middle, 15, YELLOW, 3)
    elif mode in ("LEFT PINCH", "RIGHT PINCH"):
        tip, color = (index, GREEN) if mode == "LEFT PINCH" else (middle, RED)
        center = ((thumb[0] + tip[0]) // 2, (thumb[1] + tip[1]) // 2)
        cv2.line(frame, thumb, tip, color, 4)
        cv2.circle(frame, center, 14, color, cv2.FILLED)
    else:
        cv2.line(frame, thumb, index, PURPLE, 2)
        cv2.line(frame, thumb, middle, ORANGE, 2)

    cv2.putText(frame, f"Mode: {mode}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, WHITE, 2)
    if now < controller.message_until:
        cv2.putText(frame, controller.message, (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    1, controller.message_color, 2)


def run(cap, detector):
    """Main loop: read frames, track the hand and handle gestures."""
    controller = GestureController(pyautogui.size())
    start_time = time.monotonic()
    last_timestamp_ms = -1

    while True:
        success, frame = cap.read()
        if not success:
            print("Error: failed to read a frame from the webcam.", file=sys.stderr)
            break

        # Mirror the image so movement feels natural.
        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]

        # MediaPipe expects RGB; OpenCV provides BGR.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms

        result = detector.detect_for_video(mp_image, timestamp_ms)

        # Show the active region that maps to the screen.
        pad = min(margin, frame_w // 3, frame_h // 3)
        cv2.rectangle(frame, (pad, pad), (frame_w - pad, frame_h - pad), WHITE, 2)

        if result.hand_landmarks:
            # Landmarks are normalized (0..1); convert to pixel coordinates.
            points = [(int(lm.x * frame_w), int(lm.y * frame_h))
                      for lm in result.hand_landmarks[0]]
            now = time.monotonic()
            mode = controller.update(points, (frame_w, frame_h), now)
            draw_feedback(frame, points, mode, controller, now)
        else:
            controller.reset()

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        print(
            "Error: could not open the webcam. Check that it is connected, not "
            "used by another application, and that camera access is allowed.",
            file=sys.stderr,
        )
        return 1

    try:
        try:
            detector = create_detector(get_model_path())
        except Exception as exc:
            print(f"Error: could not load the hand landmarker model: {exc}",
                  file=sys.stderr)
            return 1

        # Leaving the 'with' block closes the detector.
        with detector:
            run(cap, detector)
    except pyautogui.FailSafeException:
        print("Fail-safe triggered (mouse moved to a screen corner). Exiting.")
    except KeyboardInterrupt:
        print("Interrupted. Exiting.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
