# Antigravity Air Canvas

A real-time, gesture-controlled computer vision painting and drawing application built from scratch in Python using OpenCV and MediaPipe. 

Experience the future of interactive art by drawing in the air with hand gestures, designing geometric shapes, importing background images, toggling whiteboard views, and recording your canvas sessions.

---

## Key Features

- **Gesture-Based Control**: Complete touch-free drawing, erasing, toolbar interaction, and setting adjustments using hand structures.
- **Modern Floating Menu**: Semi-transparent rounded toolbar layout containing 5 colors, eraser, 7 drawing tools, and 8 control buttons.
- **Dynamic Whiteboard Mode**: Toggle the camera stream off to draw on a clean grid-lined whiteboard canvas while tracking hands in the background.
- **Pinch-to-Size Gesture**: Pinch thumb and index tips together and drag vertically to dynamically resize the brush or eraser.
- **Intelligent Hover-to-Click**: Select menus by simply hovering the index fingertip cursor over any button for 1 second. Features a circular visual loading progress ring.
- **Undo/Redo History**: Deque-based historical canvas management supporting up to 20 drawing rollback steps.
- **Advanced Shapes**: Support for drawing anti-aliased Freehand lines, Straight Lines, Directional Arrows, Rectangles, Circles, and Text placements.
- **Screen Recording**: Real-time canvas session recording to high-quality `.mp4` video files with frame-rate speed matching.
- **Background Image Import**: Choose local files to load as backgrounds for drawing and annotation.

---

## Hand Gesture Cheat Sheet

| Gesture | Fingers Extended | Visual Reference | Mapping Action |
| :--- | :--- | :--- | :--- |
| **Cursor Mode** | Palm Open (All 5 Up) | 🖐️ | Moves cursor. Used to hover-click toolbar items. |
| **Drawing Mode** | Index finger only | ☝️ | Draws lines or previews shape outlines. |
| **Eraser Mode** | Index & Middle (Close) | ✌️ (Closed) | Triggers temporary drawing canvas eraser. |
| **Pause Drawing** | Closed Fist (All Down) | ✊ | Pause strokes. Relocates cursor without drawing. |
| **Clear Canvas** | Thumb Up (Others Down) | 👍 | Triggers quick complete canvas wipeout. |
| **Save Drawing** | Peace Sign (Spread tips) | ✌️ (Spread) | Saves current canvas merged drawing to `saved_drawings/`. |
| **Resize Brush** | Pinch Index & Thumb | 🤏 | Pinch and slide hand vertically to scale brush diameter. |

---

## Keyboard Shortcuts

The application can also be fully operated using your keyboard:

- `+` / `=` : Increase Brush size
- `-` / `_` : Decrease Brush size
- `E` : Toggle Eraser tool
- `C` : Clear Canvas
- `S` : Save Canvas Drawing
- `U` : Undo last stroke
- `R` : Redo last undone stroke
- `ESC` : Exit application gracefully

---

## Project Structure

```
air_canvas/
│
├── air_canvas/              # Core Application Source
│   ├── config.py            # Parameters, palettes, themes, and thresholds
│   ├── hand_tracker.py      # MediaPipe Hands tracking and gesture classifier
│   ├── canvas.py            # Drawing logic, shapes, image imports, undo/redo
│   ├── ui.py                # Toolbar overlay, status bar, and hover clicker
│   ├── utils.py             # Math helpers, screen recorder, and FPS graph
│   └── main.py              # Main loop controller
│
├── requirements.txt         # Package dependencies
├── main.py                  # Root package launch wrapper
├── README.md                # System documentation
│
├── saved_drawings/          # Directory containing output PNGs (auto-created)
└── saved_recordings/        # Directory containing recorded MP4s (auto-created)
```

---

## Installation & Setup

### Prerequisites
- Python 3.12+ installed on your system.
- Webcam (built-in or USB connected).

### 1. Clone or Extract the Workspace
Navigate to the directory containing the project:
```bash
cd "Air cavar"
```

### 2. Setup Virtual Environment (Recommended)
Create and activate a clean Python virtual environment:

- **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
- **Windows**:
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```

### 3. Install Dependencies
Install the required system libraries:
```bash
pip install -r air_canvas/requirements.txt
```

### 4. Run the Application
Launch the coordinator script:
```bash
python main.py
```

---

## Code Style & Architecture
- **Object-Oriented Programming**: Clean encapsulation of responsibility across `HandTracker`, `CanvasManager`, `Toolbar`, and `AirCanvas`.
- **Type Hinting**: Full type definitions for parameters and return types across all functions.
- **PEP 8 Compliance**: Structured layout adhering strictly to standard Python coding styles.
- **Anti-Aliasing**: All lines, shapes, and texts are rendered with sub-pixel anti-aliasing (`cv2.LINE_AA`) to prevent jagged outputs.
- **Scale Invariance**: Hand gesture metrics are scaled relative to the user's distance from the camera (Wrist-to-Knuckle distance) ensuring identical performance regardless of distance.

---

## Screenshots & Demo Placeholders

*(Double-click to open images once screenshots are captured)*

1. **Webcam Camera Drawing Mode**  
   `[Placeholder: webcam_drawing_demo.png]`
2. **Dynamic Whiteboard View (Grid Overlay)**  
   `[Placeholder: whiteboard_mode_demo.png]`
3. **Pinch-to-Size Brush Adjustment**  
   `[Placeholder: pinch_size_slider_demo.png]`

---

## Future Improvements
- **Multi-User Collaboration**: Network syncing to share transparent drawing canvases across local networks.
- **AI-Powered Stroke Beautification**: Automatically snap hand-drawn shapes to mathematically perfect circles, rectangles, or lines using neural models.
- **Expanded Palette Picker**: Render a continuous HSV gradient color wheel on screen for fine-grained color matching.
- **Gesture Customization**: In-app interface to train or remap specific landmarks to custom user actions.
