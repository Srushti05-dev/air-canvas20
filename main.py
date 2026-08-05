import cv2
import numpy as np
import time
import os
import sys

# Support direct script run when executing python main.py inside air_canvas/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from .config import (
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        CAMERA_INDEX,
        TARGET_FPS,
        MIN_BRUSH_SIZE,
        MAX_BRUSH_SIZE,
        WINDOW_NAME
    )
    from .utils import (
        import_image_dialog,
        get_text_dialog,
        ScreenRecorder,
        FPSGraph,
        draw_rounded_rect,
        draw_rounded_rect_overlay
    )
    from .hand_tracker import HandTracker
    from .canvas import CanvasManager
    from .ui import Toolbar
except ImportError:
    from config import (
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        CAMERA_INDEX,
        TARGET_FPS,
        MIN_BRUSH_SIZE,
        MAX_BRUSH_SIZE,
        WINDOW_NAME
    )
    from utils import (
        import_image_dialog,
        get_text_dialog,
        ScreenRecorder,
        FPSGraph,
        draw_rounded_rect,
        draw_rounded_rect_overlay
    )
    from hand_tracker import HandTracker
    from canvas import CanvasManager
    from ui import Toolbar

class AirCanvas:
    """The central application coordinator running the primary execution loops and routing actions."""
    def __init__(self) -> None:
        self.width = DEFAULT_WIDTH
        self.height = DEFAULT_HEIGHT
        
        # Initialize video capture object
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        # Core utility components
        self.hand_tracker = HandTracker(max_hands=2)
        self.canvas_manager = CanvasManager(self.width, self.height)
        self.toolbar = Toolbar(self.width, self.height)
        self.fps_graph = FPSGraph(max_history=100)
        self.screen_recorder = ScreenRecorder(fps=30)
        
        # Operational states
        self.show_camera = True
        self.running = True
        
        # Hand status tracking
        self.prev_gesture = "NONE"
        self.last_cursor_pos = (0, 0)
        self.temp_prev_tool: Optional[str] = None
        
        # UI overlays states
        self.slider_visible = False
        self.slider_timer = 0.0
        self.notification_text = ""
        self.notification_expiry = 0.0

    def show_notification(self, text: str, duration: float = 3.0) -> None:
        """Triggers a central text notification banner."""
        self.notification_text = text
        self.notification_expiry = time.time() + duration

    def _draw_grid(self, frame: np.ndarray, tc: dict) -> None:
        """Draws classic drawing whiteboard grid lines on clean canvas."""
        grid_color = tc["grid"]
        grid_size = 40
        for x in range(0, self.width, grid_size):
            cv2.line(frame, (x, 0), (x, self.height), grid_color, 1)
        for y in range(0, self.height, grid_size):
            cv2.line(frame, (0, y), (self.width, y), grid_color, 1)

    def process_action(self, action: str) -> None:
        """Routes triggered menu item labels to coordinate functions."""
        if action == "undo":
            if self.canvas_manager.undo():
                self.show_notification("Undo Successful")
            else:
                self.show_notification("Nothing to Undo")
        elif action == "redo":
            if self.canvas_manager.redo():
                self.show_notification("Redo Successful")
            else:
                self.show_notification("Nothing to Redo")
        elif action == "clear":
            self.canvas_manager.clear()
            self.show_notification("Canvas Cleared")
        elif action == "save":
            pass  # Handled directly in loop with latest combined frame
        elif action == "camera":
            self.show_camera = not self.show_camera
            status = "Whiteboard Mode Active" if not self.show_camera else "Camera Stream Overlay ON"
            self.show_notification(status)
        elif action == "import":
            path = import_image_dialog()
            if path:
                if self.canvas_manager.import_image(path):
                    self.show_notification("Background Image Loaded")
                else:
                    self.show_notification("Failed to Load Background")
            else:
                # Cancel or Clear image background if already set
                if self.canvas_manager.bg_image is not None:
                    self.canvas_manager.remove_background()
                    self.show_notification("Background Removed")
        elif action == "theme":
            self.toolbar.toggle_theme()
            self.show_notification(f"Theme Mode: {self.toolbar.theme}")
        elif action == "record":
            if not self.screen_recorder.is_recording:
                self.screen_recorder.start(self.width, self.height)
                self.show_notification("Recording Started")
            else:
                saved_path = self.screen_recorder.stop()
                if saved_path:
                    self.show_notification(f"Video Saved: {os.path.basename(saved_path)}")
        elif action == "exit":
            self.running = False
        elif action.startswith("color_"):
            color_name = action.split("_")[1]
            self.canvas_manager.select_color(color_name)
            self.show_notification(f"Selected Color: {color_name}")
        elif action.startswith("tool_"):
            tool_name = action.split("_")[1]
            if tool_name == "Text":
                user_text = get_text_dialog()
                if user_text:
                    self.canvas_manager.pending_text = user_text
                    self.canvas_manager.select_tool("Text")
                    self.show_notification(f"Text Set: '{user_text[:15]}'")
                else:
                    self.show_notification("Text Tool Cancelled")
                    # Revert to standard brush
                    self.canvas_manager.select_tool("Freehand")
            else:
                self.canvas_manager.select_tool(tool_name)
                self.show_notification(f"Selected Tool: {tool_name}")

    def run(self) -> None:
        """Initiates loop cycles for input feed pipelines, gestures, and visual frames."""
        if not self.cap.isOpened():
            # Trigger Tkinter modal error popup
            try:
                import tkinter as tk
                from tkinter import messagebox
                root = tk.Tk()
                root.withdraw()
                messagebox.showerror(
                    "Webcam Not Found",
                    "Could not access the camera. Check connections or privacy settings."
                )
                root.destroy()
            except Exception:
                pass
            print("[FATAL ERROR] Webcam not found. Exiting application.")
            return

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, self.width, self.height)

        prev_time = time.time()

        while self.running:
            success, raw_frame = self.cap.read()
            if not success:
                print("[WARNING] Frame missed, skipping...")
                continue

            # Standard Horizontal Mirror Flip
            raw_frame = cv2.flip(raw_frame, 1)
            raw_frame = cv2.resize(raw_frame, (self.width, self.height))

            # Run tracker models (render hand skeleton landmarks on camera frame if visible)
            hands = self.hand_tracker.find_hands(raw_frame, draw=self.show_camera)

            # Render background configuration (Camera overlay or Whiteboard)
            tc = self.toolbar.get_theme_config()
            if self.show_camera:
                bg_frame = raw_frame
            else:
                bg_frame = np.full((self.height, self.width, 3), tc["bg"], dtype=np.uint8)
                self._draw_grid(bg_frame, tc)

            # Combine background frames with active drawing canvas
            combined_frame = self.canvas_manager.merge_canvas(bg_frame)

            # Evaluate hand gestures
            cursor_pos = None
            gesture = "NONE"

            if hands:
                primary_hand = hands[0]
                cursor_pos = primary_hand["index_tip"]
                gesture = primary_hand["gesture"]

                # 1. Closed Fist Gesture (Pause)
                if gesture == "CLOSED_FIST":
                    self.canvas_manager.prev_pt = None
                    self.slider_visible = False

                # 2. Thumb Up (Clear)
                elif gesture == "THUMB_UP":
                    if self.prev_gesture != "THUMB_UP":
                        self.canvas_manager.clear()
                        self.show_notification("Canvas Cleared")

                # 3. Peace Sign (Save Drawing)
                elif gesture == "PEACE_SIGN":
                    if self.prev_gesture != "PEACE_SIGN":
                        filepath = self.canvas_manager.save_drawing(combined_frame)
                        self.show_notification(f"Saved: {os.path.basename(filepath)}")

                # 4. Two Fingers (Eraser)
                elif gesture == "TWO_FINGERS":
                    if self.canvas_manager.active_tool != "Eraser":
                        self.temp_prev_tool = self.canvas_manager.active_tool
                        self.canvas_manager.select_tool("Eraser")
                    self.canvas_manager.draw_freehand(cursor_pos)
                    self.last_cursor_pos = cursor_pos

                # 5. Pinch (Dynamic size slider)
                elif gesture == "PINCH":
                    py = cursor_pos[1]
                    slider_min_y, slider_max_y = 150, 570
                    ratio = (slider_max_y - py) / (slider_max_y - slider_min_y)
                    ratio = max(0.0, min(1.0, ratio))
                    
                    new_size = int(MIN_BRUSH_SIZE + ratio * (MAX_BRUSH_SIZE - MIN_BRUSH_SIZE))
                    self.canvas_manager.brush_size = new_size
                    self.slider_visible = True
                    self.slider_timer = time.time() + 2.0

                # 6. Drawing Mode (Single index finger)
                elif gesture == "DRAWING":
                    if self.canvas_manager.active_tool == "Freehand":
                        self.canvas_manager.draw_freehand(cursor_pos)
                    elif self.canvas_manager.active_tool == "Eraser":
                        self.canvas_manager.draw_freehand(cursor_pos)
                    else:
                        # Shape Preview Modes
                        if self.canvas_manager.shape_start is None:
                            self.canvas_manager.shape_start = cursor_pos
                        self.canvas_manager.draw_shape_preview(combined_frame, cursor_pos)
                    
                    self.last_cursor_pos = cursor_pos
                    self.slider_visible = False

                # Reset line joins when not drawing
                if gesture != "DRAWING" and gesture != "TWO_FINGERS":
                    self.canvas_manager.prev_pt = None

                # Cursor drawing in selection/menu zones
                if gesture == "PALM_OPEN" or cursor_pos[1] < self.toolbar.y2 + 10:
                    cv2.circle(combined_frame, cursor_pos, 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(combined_frame, cursor_pos, 8, tc["accent"], 2, cv2.LINE_AA)

            # Restore active drawing tools if Two Fingers Eraser gesture terminates
            if self.prev_gesture == "TWO_FINGERS" and gesture != "TWO_FINGERS":
                if self.temp_prev_tool is not None:
                    self.canvas_manager.select_tool(self.temp_prev_tool)
                    self.temp_prev_tool = None

            # Commit Shape designs on drawing gesture release
            if self.prev_gesture == "DRAWING" and gesture != "DRAWING":
                if self.canvas_manager.shape_start is not None:
                    self.canvas_manager.commit_shape(self.last_cursor_pos)

            self.prev_gesture = gesture

            # Real-time FPS computations
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if curr_time != prev_time else TARGET_FPS
            prev_time = curr_time
            self.fps_graph.update(fps)

            # Draw Toolbar overlay and process hover-to-click operations
            action = self.toolbar.draw_toolbar(
                combined_frame,
                self.canvas_manager.current_color_name,
                self.canvas_manager.active_tool,
                self.screen_recorder.is_recording,
                cursor_pos
            )
            if action:
                if action == "save":
                    filepath = self.canvas_manager.save_drawing(combined_frame)
                    self.show_notification(f"Saved: {os.path.basename(filepath)}")
                else:
                    self.process_action(action)

            # Draw footer status panel
            self.toolbar.draw_status_bar(
                combined_frame,
                self.canvas_manager.current_color_name,
                self.canvas_manager.active_tool,
                self.canvas_manager.brush_size,
                self.canvas_manager.eraser_size,
                self.screen_recorder.is_recording,
                gesture
            )

            # Draw vertical brush size gauge/slider
            if self.slider_visible or time.time() < self.slider_timer:
                slider_min_y, slider_max_y = 150, 570
                # Slider track
                cv2.line(combined_frame, (35, slider_min_y), (35, slider_max_y), tc["toolbar_bg"], 6, cv2.LINE_AA)
                cv2.line(combined_frame, (35, slider_min_y), (35, slider_max_y), tc["fg"], 2, cv2.LINE_AA)
                
                # Slider handle indicator
                ratio = (self.canvas_manager.brush_size - MIN_BRUSH_SIZE) / (MAX_BRUSH_SIZE - MIN_BRUSH_SIZE)
                handle_y = int(slider_max_y - ratio * (slider_max_y - slider_min_y))
                cv2.circle(combined_frame, (35, handle_y), 11, tc["accent"], -1, cv2.LINE_AA)
                cv2.circle(combined_frame, (35, handle_y), 13, tc["text"], 1, cv2.LINE_AA)
                
                # Text value
                cv2.putText(combined_frame, f"{self.canvas_manager.brush_size}px", (55, handle_y + 4), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, tc["text"], 1, cv2.LINE_AA)
                cv2.putText(combined_frame, "SIZE", (15, slider_min_y - 12), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, tc["text"], 1, cv2.LINE_AA)

            # Draw active FPS history line plot
            self.fps_graph.draw(combined_frame, self.width - 180, 80, tc)

            # Draw in-app alerts / banners
            if time.time() < self.notification_expiry:
                label_size = cv2.getTextSize(self.notification_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
                card_w = label_size[0] + 40
                card_h = 30
                cx1 = (self.width - card_w) // 2
                cy1 = 80
                cx2 = cx1 + card_w
                cy2 = cy1 + card_h
                
                draw_rounded_rect_overlay(combined_frame, (cx1, cy1), (cx2, cy2), tc["accent"], alpha=0.88, radius=8)
                draw_rounded_rect(combined_frame, (cx1, cy1), (cx2, cy2), (255, 255, 255), radius=8, thickness=1)
                
                tx = cx1 + (card_w - label_size[0]) // 2
                ty = cy1 + (card_h + label_size[1]) // 2
                cv2.putText(combined_frame, self.notification_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

            # Screen Record write frame
            self.screen_recorder.write(combined_frame)

            # Present window output
            cv2.imshow(WINDOW_NAME, combined_frame)

            # Listen keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC key
                self.running = False
            elif key == ord('+') or key == ord('='):
                self.canvas_manager.brush_size = min(MAX_BRUSH_SIZE, self.canvas_manager.brush_size + 2)
                self.show_notification(f"Brush: {self.canvas_manager.brush_size}px")
            elif key == ord('-') or key == ord('_'):
                self.canvas_manager.brush_size = max(MIN_BRUSH_SIZE, self.canvas_manager.brush_size - 2)
                self.show_notification(f"Brush: {self.canvas_manager.brush_size}px")
            elif key in [ord('c'), ord('C')]:
                self.process_action("clear")
            elif key in [ord('u'), ord('U')]:
                self.process_action("undo")
            elif key in [ord('r'), ord('R')]:
                self.process_action("redo")
            elif key in [ord('e'), ord('E')]:
                self.canvas_manager.select_tool("Eraser")
                self.show_notification("Tool: Eraser")
            elif key in [ord('s'), ord('S')]:
                filepath = self.canvas_manager.save_drawing(combined_frame)
                self.show_notification(f"Saved: {os.path.basename(filepath)}")

        # Termination cleanup
        if self.screen_recorder.is_recording:
            self.screen_recorder.stop()
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AirCanvas()
    app.run()
