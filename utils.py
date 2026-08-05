import cv2
import numpy as np
import time
import os
from typing import Tuple, List, Optional

def get_distance(pt1: Tuple[float, float] | np.ndarray, pt2: Tuple[float, float] | np.ndarray) -> float:
    """Calculate Euclidean distance between two points."""
    return float(np.linalg.norm(np.array(pt1) - np.array(pt2)))

def draw_rounded_rect(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], 
                      color: Tuple[int, int, int], radius: int = 10, thickness: int = -1) -> None:
    """Draw a rounded rectangle using OpenCV shapes."""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Normalize coordinates
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    
    w = x2 - x1
    h = y2 - y1
    r = min(radius, w // 2, h // 2)
    
    if r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        return

    if thickness < 0:
        # Filled rounded rectangle
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        # Outline only
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, thickness, cv2.LINE_AA)

def draw_rounded_rect_overlay(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], 
                              color: Tuple[int, int, int], alpha: float = 0.6, radius: int = 10, thickness: int = -1) -> None:
    """Draw a semi-transparent rounded rectangle onto an image."""
    overlay = img.copy()
    draw_rounded_rect(overlay, pt1, pt2, color, radius, thickness)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)

def import_image_dialog() -> Optional[str]:
    """Open a Tkinter file chooser dialog to pick an image path."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()  # Hide main window
        root.attributes('-topmost', True)  # Bring dialog to front
        file_path = filedialog.askopenfilename(
            title="Import Background Image",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.webp")]
        )
        root.destroy()
        return file_path if file_path else None
    except Exception as e:
        print(f"Error opening file dialog: {e}")
        return None

def get_text_dialog() -> Optional[str]:
    """Open a Tkinter simple dialog to get text input for the text tool."""
    try:
        import tkinter as tk
        from tkinter import simpledialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        user_text = simpledialog.askstring("Text Tool", "Enter text to write:")
        root.destroy()
        return user_text
    except Exception as e:
        print(f"Error opening text dialog: {e}")
        return None

class ScreenRecorder:
    """Handles real-time video recording of the combined interface frame."""
    def __init__(self, output_dir: str = "saved_recordings", fps: int = 30) -> None:
        self.output_dir = output_dir
        self.fps = fps
        self.writer: Optional[cv2.VideoWriter] = None
        self.is_recording = False
        self.filename: Optional[str] = None
        self.last_frame_time = 0.0

    def start(self, width: int, height: int) -> None:
        if self.is_recording:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.output_dir, f"recording_{timestamp}.mp4")
        
        # Codec configuration
        # mp4v is universally supported on macOS, Windows, and Linux
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(self.filename, fourcc, self.fps, (width, height))
        self.is_recording = True
        self.last_frame_time = time.time()

    def write(self, frame: np.ndarray) -> None:
        if self.is_recording and self.writer is not None:
            curr_time = time.time()
            # Constrain frame writes to match the target FPS
            if curr_time - self.last_frame_time >= 1.0 / self.fps:
                self.writer.write(frame)
                self.last_frame_time = curr_time

    def stop(self) -> Optional[str]:
        if not self.is_recording:
            return None
        self.is_recording = False
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        saved_path = self.filename
        self.filename = None
        return saved_path

class FPSGraph:
    """Renders a running line graph of FPS history on the screen."""
    def __init__(self, max_history: int = 100, width: int = 160, height: int = 50) -> None:
        self.max_history = max_history
        self.width = width
        self.height = height
        self.history: List[float] = []

    def update(self, fps: float) -> None:
        self.history.append(fps)
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def draw(self, img: np.ndarray, x: int, y: int, theme_config: dict) -> None:
        # Background panel
        draw_rounded_rect_overlay(img, (x, y), (x + self.width, y + self.height), theme_config["toolbar_bg"], alpha=0.5, radius=8)
        
        if len(self.history) < 2:
            return
            
        # Draw min/max levels and plot lines
        max_val = max(max(self.history), 45.0)
        min_val = 0.0
        val_range = max_val - min_val if max_val != min_val else 1.0
        
        points = []
        for i, val in enumerate(self.history):
            px = x + int(i * (self.width / self.max_history))
            # Coordinate scaling
            ratio = (val - min_val) / val_range
            py = y + self.height - int(ratio * (self.height - 15)) - 5
            points.append((px, py))
            
        for i in range(len(points) - 1):
            cv2.line(img, points[i], points[i+1], theme_config["accent"], 1, cv2.LINE_AA)
            
        curr_fps = self.history[-1]
        cv2.putText(img, f"FPS: {curr_fps:.1f}", (x + 8, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, theme_config["text"], 1, cv2.LINE_AA)
