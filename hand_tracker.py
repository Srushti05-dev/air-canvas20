import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional, Any
import mediapipe as mp

try:
    import mediapipe.python.solutions.hands as mp_hands
    import mediapipe.python.solutions.drawing_utils as mp_draw
except ImportError:
    # Alternative import formats depending on distribution
    import mediapipe.solutions.hands as mp_hands
    import mediapipe.solutions.drawing_utils as mp_draw
try:
    from .config import (
        MIN_DETECTION_CONFIDENCE,
        MIN_TRACKING_CONFIDENCE,
        PINCH_THRESHOLD,
        PEACE_THRESHOLD,
        SMOOTHING_FACTOR
    )
    from .utils import get_distance
except ImportError:
    from config import (
        MIN_DETECTION_CONFIDENCE,
        MIN_TRACKING_CONFIDENCE,
        PINCH_THRESHOLD,
        PEACE_THRESHOLD,
        SMOOTHING_FACTOR
    )
    from utils import get_distance

class HandTracker:
    """Handles hand detection, tracking, skeleton rendering, and gesture recognition."""
    def __init__(self, max_hands: int = 2) -> None:
        self.mp_hands = mp_hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE
        )
        self.mp_draw = mp_draw
        
        # History of smoothed coordinates for each hand to prevent jitter
        # Key: hand_index (0 or 1), Value: (x, y)
        self.smoothed_tips: Dict[int, Tuple[float, float]] = {}

    def find_hands(self, img: np.ndarray, draw: bool = True) -> List[Dict[str, Any]]:
        """Processes the frame, draws hand skeletons, and returns details of detected hands."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        hands_list = []
        
        if results.multi_hand_landmarks and results.multi_handedness:
            h, w, c = img.shape
            for idx, (hand_lms, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                # Extract landmarks as pixel coordinates
                landmarks = []
                for lm in hand_lms.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmarks.append((cx, cy, lm.z))
                
                # Hand label: "Left" or "Right"
                hand_label = handedness.classification[0].label
                
                # Determine extended fingers
                fingers_up = self._detect_fingers_up(landmarks, hand_label)
                
                # Classify gesture
                gesture = self._classify_gesture(landmarks, fingers_up, hand_label)
                
                # Apply coordinate smoothing on index tip (Landmark 8)
                raw_tip = (landmarks[8][0], landmarks[8][1])
                smoothed_tip = self._smooth_coordinates(idx, raw_tip)
                
                # Compute bounding box
                xs = [lm[0] for lm in landmarks]
                ys = [lm[1] for lm in landmarks]
                bbox = (min(xs) - 10, min(ys) - 10, max(xs) - min(xs) + 20, max(ys) - min(ys) + 20)
                
                hands_list.append({
                    "landmarks": landmarks,
                    "raw_index_tip": raw_tip,
                    "index_tip": smoothed_tip,
                    "label": hand_label,
                    "fingers_up": fingers_up,
                    "gesture": gesture,
                    "bbox": bbox
                })
                
                if draw:
                    self._draw_custom_skeleton(img, hand_lms)
                    
        else:
            # Clear smoothing history if no hands detected
            self.smoothed_tips.clear()
            
        return hands_list

    def _smooth_coordinates(self, hand_idx: int, raw_tip: Tuple[float, float]) -> Tuple[int, int]:
        """Apply exponential moving average to smooth cursor coordinates."""
        if hand_idx not in self.smoothed_tips:
            self.smoothed_tips[hand_idx] = raw_tip
            return int(raw_tip[0]), int(raw_tip[1])
            
        prev_x, prev_y = self.smoothed_tips[hand_idx]
        alpha = 1.0 - SMOOTHING_FACTOR
        
        smooth_x = alpha * raw_tip[0] + (1 - alpha) * prev_x
        smooth_y = alpha * raw_tip[1] + (1 - alpha) * prev_y
        
        self.smoothed_tips[hand_idx] = (smooth_x, smooth_y)
        return int(smooth_x), int(smooth_y)

    def _detect_fingers_up(self, lm: List[Tuple[int, int, float]], hand_label: str) -> List[bool]:
        """Determines which of the 5 fingers are currently raised/extended."""
        fingers = []
        
        # 1. Thumb: Check based on relative lateral position of Tip (4) vs IP joint (3) and MCP (2)
        # We also check if it's pointing upward
        if hand_label == "Right":
            thumb_extended = lm[4][0] > lm[2][0]
        else:
            thumb_extended = lm[4][0] < lm[2][0]
            
        # Also check if it's pointing up (vertical thumb up)
        thumb_upward = lm[4][1] < lm[3][1] < lm[2][1]
        
        fingers.append(thumb_extended or thumb_upward)
        
        # 2. Index: Tip (8) is above PIP (6)
        fingers.append(lm[8][1] < lm[6][1])
        
        # 3. Middle: Tip (12) is above PIP (10)
        fingers.append(lm[12][1] < lm[10][1])
        
        # 4. Ring: Tip (16) is above PIP (14)
        fingers.append(lm[16][1] < lm[14][1])
        
        # 5. Pinky: Tip (20) is above PIP (18)
        fingers.append(lm[20][1] < lm[18][1])
        
        return fingers

    def _classify_gesture(self, lm: List[Tuple[int, int, float]], fingers: List[bool], hand_label: str) -> str:
        """Classifies the hand layout into a recognized interaction gesture."""
        # Extract individual finger states
        thumb, index, middle, ring, pinky = fingers
        
        # Calculate scale-invariant hand reference size (Wrist to Middle Knuckle)
        hand_scale = get_distance(lm[0][:2], lm[9][:2])
        if hand_scale == 0:
            hand_scale = 1.0

        # Measure index-thumb pinch distance
        pinch_dist = get_distance(lm[8][:2], lm[4][:2])
        pinch_ratio = pinch_dist / hand_scale
        
        # Measure index-middle tip distance (for peace sign vs eraser)
        peace_dist = get_distance(lm[8][:2], lm[12][:2])
        peace_ratio = peace_dist / hand_scale

        # 1. Palm Open (Cursor Mode)
        # All 5 fingers extended, or at least 4 main fingers extended
        if index and middle and ring and pinky:
            return "PALM_OPEN"
            
        # 2. Closed Fist (Pause Drawing)
        # All fingers folded
        if not index and not middle and not ring and not pinky:
            return "CLOSED_FIST"
            
        # 3. Thumb Up (Clear Canvas)
        # Only thumb is extended and pointing upward, others folded
        # We check y position of thumb tip vs wrist and MCP
        if thumb and not index and not middle and not ring and not pinky:
            if lm[4][1] < lm[2][1]: # Thumb tip is higher than thumb knuckle
                return "THUMB_UP"

        # 4. Peace Sign (Save) vs Two Fingers (Eraser)
        # Index and Middle are extended, Ring and Pinky are folded
        if index and middle and not ring and not pinky:
            if peace_ratio > 0.45:
                return "PEACE_SIGN"
            else:
                return "TWO_FINGERS"
                
        # 5. Pinch Gesture (Change Brush Size)
        # Index and Thumb tips pinched close, Middle, Ring, Pinky folded
        if pinch_ratio < 0.20 and not middle and not ring:
            return "PINCH"
            
        # 6. Drawing Mode
        # Only Index finger is extended
        if index and not middle and not ring and not pinky:
            return "DRAWING"
            
        return "UNKNOWN"

    def _draw_custom_skeleton(self, img: np.ndarray, hand_lms: Any) -> None:
        """Renders the hand skeleton with custom high-tech visual formatting."""
        # Define connection line colors (Light neon blue in BGR: 235, 145, 30)
        line_color = (235, 145, 30)
        # Landmark point colors (Pure White)
        point_color = (255, 255, 255)
        # Key tip colors (Crimson Red: 59, 76, 255)
        tip_color = (59, 76, 255)
        
        h, w, c = img.shape
        landmarks = []
        for lm in hand_lms.landmark:
            cx, cy = int(lm.x * w), int(lm.y * h)
            landmarks.append((cx, cy))
            
        # Draw connections manually for finer styling
        for connection in self.mp_hands.HAND_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]
            cv2.line(img, landmarks[start_idx], landmarks[end_idx], line_color, 2, cv2.LINE_AA)
            
        # Draw landmarks
        key_tips = [4, 8, 12, 16, 20]
        for idx, pt in enumerate(landmarks):
            if idx in key_tips:
                cv2.circle(img, pt, 5, tip_color, -1, cv2.LINE_AA)
                cv2.circle(img, pt, 7, tip_color, 1, cv2.LINE_AA)
            else:
                cv2.circle(img, pt, 4, point_color, -1, cv2.LINE_AA)
