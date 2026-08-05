import cv2
import numpy as np
import time
import os
from collections import deque
from typing import Tuple, List, Optional
try:
    from .config import (
        SAVE_DIR,
        DEFAULT_BRUSH_SIZE,
        DEFAULT_ERASER_SIZE,
        COLORS
    )
    from .utils import get_distance, draw_rounded_rect
except ImportError:
    from config import (
        SAVE_DIR,
        DEFAULT_BRUSH_SIZE,
        DEFAULT_ERASER_SIZE,
        COLORS
    )
    from utils import get_distance, draw_rounded_rect

class CanvasManager:
    """Manages the drawing canvas, active tools, imported images, and Undo/Redo operations."""
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        
        # Transparent drawing canvas (3-channel black, where black represents transparency)
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Imported background image (if any)
        self.bg_image: Optional[np.ndarray] = None
        
        # Undo and Redo stacks for history management
        self.undo_stack: deque = deque(maxlen=20)
        self.redo_stack: deque = deque(maxlen=20)
        
        # Drawing state tracking
        self.prev_pt: Optional[Tuple[int, int]] = None
        self.brush_size = DEFAULT_BRUSH_SIZE
        self.eraser_size = DEFAULT_ERASER_SIZE
        self.current_color_name = "Red"
        self.current_color = COLORS["Red"]
        
        # Shape Drawing parameters
        self.active_tool = "Freehand"  # Options: Freehand, Eraser, Line, Arrow, Rectangle, Circle, Text
        self.shape_start: Optional[Tuple[int, int]] = None
        
        # Text tool parameters
        self.pending_text: Optional[str] = None

    def push_state(self) -> None:
        """Pushes the current canvas state onto the undo stack and clears redo history."""
        self.undo_stack.append(self.canvas.copy())
        self.redo_stack.clear()

    def undo(self) -> bool:
        """Restores the canvas to the previous state."""
        if len(self.undo_stack) > 0:
            self.redo_stack.append(self.canvas.copy())
            self.canvas = self.undo_stack.pop()
            return True
        return False

    def redo(self) -> bool:
        """Re-applies the last undone drawing action."""
        if len(self.redo_stack) > 0:
            self.undo_stack.append(self.canvas.copy())
            self.canvas = self.redo_stack.pop()
            return True
        return False

    def clear(self) -> None:
        """Clears the drawing canvas and pushes the state to undo history."""
        self.push_state()
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.prev_pt = None
        self.shape_start = None

    def select_color(self, color_name: str) -> None:
        """Sets the current drawing color."""
        if color_name in COLORS:
            self.current_color_name = color_name
            self.current_color = COLORS[color_name]
            if self.active_tool == "Eraser":
                self.active_tool = "Freehand"

    def select_tool(self, tool_name: str) -> None:
        """Sets the current active drawing tool/shape mode."""
        self.active_tool = tool_name
        self.prev_pt = None
        self.shape_start = None

    def draw_freehand(self, curr_pt: Tuple[int, int]) -> None:
        """Draws freehand strokes on the canvas with interpolation to smooth lines."""
        if self.prev_pt is None:
            self.prev_pt = curr_pt
            return

        # If eraser, we draw black to mask out pixels
        color = (0, 0, 0) if self.active_tool == "Eraser" else self.current_color
        size = self.eraser_size if self.active_tool == "Eraser" else self.brush_size
        
        # Draw anti-aliased line and filling circles at joints
        cv2.line(self.canvas, self.prev_pt, curr_pt, color, size, cv2.LINE_AA)
        cv2.circle(self.canvas, curr_pt, size // 2, color, -1, cv2.LINE_AA)
        
        self.prev_pt = curr_pt

    def draw_shape_preview(self, frame: np.ndarray, curr_pt: Tuple[int, int]) -> None:
        """Renders the preview of shapes dynamically before they are committed."""
        if self.shape_start is None:
            return

        # Draw the shape onto a copy of the frame to show real-time preview
        start = self.shape_start
        end = curr_pt
        color = self.current_color
        size = self.brush_size

        if self.active_tool == "Line":
            cv2.line(frame, start, end, color, size, cv2.LINE_AA)
        elif self.active_tool == "Arrow":
            cv2.arrowedLine(frame, start, end, color, size, tipLength=0.15, line_type=cv2.LINE_AA)
        elif self.active_tool == "Rectangle":
            cv2.rectangle(frame, start, end, color, size, cv2.LINE_AA)
        elif self.active_tool == "Circle":
            radius = int(get_distance(start, end))
            cv2.circle(frame, start, radius, color, size, cv2.LINE_AA)
        elif self.active_tool == "Text":
            text = self.pending_text if self.pending_text else "Air Canvas"
            # Draw preview text at current point
            cv2.putText(frame, text, curr_pt, cv2.FONT_HERSHEY_SIMPLEX, size * 0.1, color, max(1, size // 4), cv2.LINE_AA)

    def commit_shape(self, end_pt: Tuple[int, int]) -> None:
        """Commits the finalized shape to the persistent drawing canvas."""
        if self.shape_start is None:
            return

        self.push_state()
        start = self.shape_start
        end = end_pt
        color = self.current_color
        size = self.brush_size

        if self.active_tool == "Line":
            cv2.line(self.canvas, start, end, color, size, cv2.LINE_AA)
        elif self.active_tool == "Arrow":
            cv2.arrowedLine(self.canvas, start, end, color, size, tipLength=0.15, line_type=cv2.LINE_AA)
        elif self.active_tool == "Rectangle":
            cv2.rectangle(self.canvas, start, end, color, size, cv2.LINE_AA)
        elif self.active_tool == "Circle":
            radius = int(get_distance(start, end))
            cv2.circle(self.canvas, start, radius, color, size, cv2.LINE_AA)
        elif self.active_tool == "Text":
            text = self.pending_text if self.pending_text else "Air Canvas"
            cv2.putText(self.canvas, text, end_pt, cv2.FONT_HERSHEY_SIMPLEX, size * 0.1, color, max(1, size // 4), cv2.LINE_AA)
            self.pending_text = None

        self.shape_start = None
        self.prev_pt = None

    def merge_canvas(self, frame: np.ndarray) -> np.ndarray:
        """Merges drawing canvas and imported image on top of raw webcam frame."""
        # Step 1: Base background is either imported image or raw frame
        if self.bg_image is not None:
            # Scale background image to frame size if not matching
            if self.bg_image.shape[:2] != frame.shape[:2]:
                self.bg_image = cv2.resize(self.bg_image, (frame.shape[1], frame.shape[0]))
            base_frame = self.bg_image.copy()
        else:
            base_frame = frame.copy()

        # Step 2: Overlay drawing canvas
        # Since black (0,0,0) is transparency, create mask of any non-black pixels
        canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, drawing_mask = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY)
        
        # Place drawings on base frame using mask
        base_frame[drawing_mask > 0] = self.canvas[drawing_mask > 0]
        return base_frame

    def import_image(self, file_path: str) -> bool:
        """Imports an image to use as background."""
        if not os.path.exists(file_path):
            return False
        img = cv2.imread(file_path)
        if img is not None:
            self.bg_image = cv2.resize(img, (self.width, self.height))
            return True
        return False

    def remove_background(self) -> None:
        """Removes the imported background image."""
        self.bg_image = None

    def save_drawing(self, combined_frame: np.ndarray) -> str:
        """Saves current combined drawing to disk."""
        os.makedirs(SAVE_DIR, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"drawing_{timestamp}.png"
        filepath = os.path.join(SAVE_DIR, filename)
        
        # Write image (OpenCV expects BGR, which combined_frame already is)
        cv2.imwrite(filepath, combined_frame)
        return filepath
