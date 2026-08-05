import os

# Application Settings
WINDOW_NAME = "Antigravity Air Canvas"
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
CAMERA_INDEX = 0
TARGET_FPS = 60

# MediaPipe Settings
MIN_DETECTION_CONFIDENCE = 0.75
MIN_TRACKING_CONFIDENCE = 0.75

# File Management
SAVE_DIR = "saved_drawings"
RECORD_DIR = "saved_recordings"

# Ensure directories exist
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RECORD_DIR, exist_ok=True)

# Aesthetic Palette (BGR Format for OpenCV)
# Curated high-contrast, modern colors
COLORS = {
    "Red": (59, 76, 255),      # Crimson red
    "Blue": (235, 145, 30),     # Electric neon blue
    "Green": (120, 220, 80),    # Soft pastel green
    "Yellow": (80, 220, 255),   # Radiant warm yellow
    "White": (245, 245, 245),   # Pure off-white
    "Black": (30, 30, 30),      # Sleek obsidian black (Dark UI frame / Eraser)
}

COLOR_PICKER_SPECTRUM = [
    ("Red", COLORS["Red"]),
    ("Blue", COLORS["Blue"]),
    ("Green", COLORS["Green"]),
    ("Yellow", COLORS["Yellow"]),
    ("White", COLORS["White"]),
    ("Eraser (Black)", COLORS["Black"])
]

# UI Themes
THEMES = {
    "DARK": {
        "bg": (20, 20, 20),
        "fg": (240, 240, 240),
        "toolbar_bg": (35, 35, 35),
        "button_bg": (50, 50, 50),
        "button_hover": (70, 70, 70),
        "accent": (235, 145, 30),
        "text": (255, 255, 255),
        "grid": (40, 40, 40)
    },
    "LIGHT": {
        "bg": (245, 245, 245),
        "fg": (30, 30, 30),
        "toolbar_bg": (225, 225, 225),
        "button_bg": (200, 200, 200),
        "button_hover": (180, 180, 180),
        "accent": (59, 76, 255),
        "text": (20, 20, 20),
        "grid": (220, 220, 220)
    }
}

# Drawing Settings
MIN_BRUSH_SIZE = 2
MAX_BRUSH_SIZE = 50
DEFAULT_BRUSH_SIZE = 8
DEFAULT_ERASER_SIZE = 30

# Gesture Thresholds (relative distances or timing)
HOVER_CLICK_DELAY = 1.0  # seconds
PINCH_THRESHOLD = 30     # pixels (distance between index tip and thumb tip)
GRAB_THRESHOLD = 35      # pixels (average distance for fist detection)
PEACE_THRESHOLD = 50     # pixels (distance to distinguish peace sign from eraser)
SMOOTHING_FACTOR = 0.5   # Coordinate interpolation weight (0 = no smoothing, 1 = static)
