import cv2
import numpy as np
import time
from typing import Tuple, List, Dict, Optional, Any, Callable
try:
    from .config import (
        THEMES,
        COLORS,
        COLOR_PICKER_SPECTRUM,
        HOVER_CLICK_DELAY
    )
    from .utils import draw_rounded_rect, draw_rounded_rect_overlay
except ImportError:
    from config import (
        THEMES,
        COLORS,
        COLOR_PICKER_SPECTRUM,
        HOVER_CLICK_DELAY
    )
    from utils import draw_rounded_rect, draw_rounded_rect_overlay

class UIButton:
    """Represents an interactive button on the OpenCV toolbar."""
    def __init__(self, label: str, x1: int, y1: int, x2: int, y2: int, 
                 btn_type: str, value: Any, action: str) -> None:
        self.label = label
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.type = btn_type  # "color", "tool", "action"
        self.value = value
        self.action = action
        
        # Hover tracking
        self.hover_start: Optional[float] = None
        self.is_clicked = False

    def is_inside(self, x: int, y: int) -> bool:
        """Check if coordinates are inside the button boundary."""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def reset_hover(self) -> None:
        """Reset the hover timer."""
        self.hover_start = None
        self.is_clicked = False

    def start_hover(self) -> None:
        """Starts hover timer if not already active."""
        if self.hover_start is None:
            self.hover_start = time.time()

    def get_hover_progress(self) -> float:
        """Returns the hover progress from 0.0 to 1.0."""
        if self.hover_start is None:
            return 0.0
        elapsed = time.time() - self.hover_start
        progress = elapsed / HOVER_CLICK_DELAY
        return min(progress, 1.0)


class Toolbar:
    """Manages the top floating control panel, button layout, theme switching, and interactive widgets."""
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.theme = "DARK"
        self.buttons: List[UIButton] = []
        
        # Setup coordinates
        self.y1 = 12
        self.y2 = 62
        
        self._initialize_buttons()

    def _initialize_buttons(self) -> None:
        """Lays out the buttons inside the toolbar dynamically."""
        self.buttons.clear()
        
        # Geometry constants
        btn_w = 46
        btn_h = 36
        gap = 6
        x_offset = 24
        
        # 1. Add Color Buttons
        for name, bgr in COLOR_PICKER_SPECTRUM:
            self.buttons.append(UIButton(
                label=name,
                x1=x_offset,
                y1=self.y1 + 5,
                x2=x_offset + btn_w,
                y2=self.y2 - 5,
                btn_type="color",
                value=bgr,
                action=f"color_{name}"
            ))
            x_offset += btn_w + gap

        # Space/Divider
        x_offset += 10

        # 2. Add Tool Buttons (Drawing and Shapes)
        tools = [
            ("Free", "Freehand"),
            ("Eras", "Eraser"),
            ("Line", "Line"),
            ("Arrw", "Arrow"),
            ("Rect", "Rectangle"),
            ("Circ", "Circle"),
            ("Text", "Text")
        ]
        for label, tool_val in tools:
            self.buttons.append(UIButton(
                label=label,
                x1=x_offset,
                y1=self.y1 + 5,
                x2=x_offset + btn_w,
                y2=self.y2 - 5,
                btn_type="tool",
                value=tool_val,
                action=f"tool_{tool_val}"
            ))
            x_offset += btn_w + gap

        # Space/Divider
        x_offset += 10

        # 3. Add Operation Actions
        actions = [
            ("Undo", "undo"),
            ("Redo", "redo"),
            ("Clr", "clear"),
            ("Save", "save"),
            ("Cam", "camera"),
            ("Img", "import"),
            ("Thme", "theme"),
            ("Rec", "record"),
            ("Exit", "exit")
        ]
        for label, act_val in actions:
            self.buttons.append(UIButton(
                label=label,
                x1=x_offset,
                y1=self.y1 + 5,
                x2=x_offset + btn_w,
                y2=self.y2 - 5,
                btn_type="action",
                value=act_val,
                action=act_val
            ))
            x_offset += btn_w + gap

    def toggle_theme(self) -> None:
        """Toggles between Dark and Light UI themes."""
        self.theme = "LIGHT" if self.theme == "DARK" else "DARK"

    def get_theme_config(self) -> dict:
        """Gets current theme configuration variables."""
        return THEMES[self.theme]

    def draw_toolbar(self, frame: np.ndarray, active_color_name: str, active_tool: str, 
                     is_recording: bool, cursor_pos: Optional[Tuple[int, int]] = None) -> Optional[str]:
        """Draws the top toolbar, buttons, cursor hover rings, and returns action if clicked."""
        tc = self.get_theme_config()
        
        # Draw background panel
        draw_rounded_rect_overlay(frame, (10, self.y1), (self.width - 10, self.y2), tc["toolbar_bg"], alpha=0.75, radius=12)
        draw_rounded_rect(frame, (10, self.y1), (self.width - 10, self.y2), tc["fg"], radius=12, thickness=1)

        triggered_action = None
        cx, cy = cursor_pos if cursor_pos is not None else (-1, -1)

        # Draw buttons
        for btn in self.buttons:
            is_hovered = btn.is_inside(cx, cy)
            
            # Hover detection and trigger mechanics
            if is_hovered:
                btn.start_hover()
                progress = btn.get_hover_progress()
                
                # Draw circular cursor overlay
                cv2.circle(frame, (cx, cy), 15, tc["accent"], 1, cv2.LINE_AA)
                cv2.ellipse(frame, (cx, cy), (15, 15), 0, -90, -90 + int(progress * 360), tc["accent"], 3, cv2.LINE_AA)
                
                if progress >= 1.0 and not btn.is_clicked:
                    btn.is_clicked = True
                    triggered_action = btn.action
            else:
                btn.reset_hover()

            # Determine button states and styling
            btn_bg = tc["button_bg"]
            btn_text_color = tc["text"]
            border_thickness = 1
            border_color = tc["fg"]

            # Color styling
            if btn.type == "color":
                btn_bg = btn.value
                border_color = tc["fg"]
                
                # Highlight if selected
                if btn.label == active_color_name:
                    border_color = tc["accent"]
                    border_thickness = 3
                elif is_hovered:
                    border_color = (255, 255, 255)
                    border_thickness = 2
                    
                # Draw solid colored circle/rect
                cv2.circle(frame, ((btn.x1 + btn.x2)//2, (btn.y1 + btn.y2)//2), (btn.y2 - btn.y1)//2 - 2, btn_bg, -1, cv2.LINE_AA)
                cv2.circle(frame, ((btn.x1 + btn.x2)//2, (btn.y1 + btn.y2)//2), (btn.y2 - btn.y1)//2 - 2, border_color, border_thickness, cv2.LINE_AA)
                continue

            # Tool styling
            elif btn.type == "tool":
                if btn.value == active_tool:
                    btn_bg = tc["accent"]
                    btn_text_color = (255, 255, 255) if self.theme == "DARK" else (245, 245, 245)
                    border_color = tc["accent"]
                elif is_hovered:
                    btn_bg = tc["button_hover"]

            # Action styling
            elif btn.type == "action":
                if is_hovered:
                    btn_bg = tc["button_hover"]
                # Special styling for record button
                if btn.value == "record" and is_recording:
                    btn_bg = (59, 76, 255)  # Flash red
                    btn_text_color = (255, 255, 255)

            # Draw button background
            draw_rounded_rect(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), btn_bg, radius=6)
            draw_rounded_rect(frame, (btn.x1, btn.y1), (btn.x2, btn.y2), border_color, radius=6, thickness=border_thickness)

            # Write text label
            text_size = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
            tx = btn.x1 + (btn_w - text_size[0]) // 2
            ty = btn.y1 + (btn_h + text_size[1]) // 2
            cv2.putText(frame, btn.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.35, btn_text_color, 1, cv2.LINE_AA)

        return triggered_action

    def draw_status_bar(self, frame: np.ndarray, active_color_name: str, active_tool: str, 
                         brush_size: int, eraser_size: int, is_recording: bool, gesture: str) -> None:
        """Renders the footer status bar displaying canvas state, keys, and camera controls."""
        tc = self.get_theme_config()
        bottom_y1 = self.height - 62
        bottom_y2 = self.height - 12
        
        # Background
        draw_rounded_rect_overlay(frame, (10, bottom_y1), (self.width - 10, bottom_y2), tc["toolbar_bg"], alpha=0.75, radius=12)
        draw_rounded_rect(frame, (10, bottom_y1), (self.width - 10, bottom_y2), tc["fg"], radius=12, thickness=1)

        # Build Status Info
        color_bgr = COLORS.get(active_color_name, (255, 255, 255))
        
        # Draw status text: Color Indicator + Labels
        cv2.circle(frame, (35, (bottom_y1 + bottom_y2)//2), 8, color_bgr, -1, cv2.LINE_AA)
        cv2.circle(frame, (35, (bottom_y1 + bottom_y2)//2), 8, tc["text"], 1, cv2.LINE_AA)
        
        status_text = f"Color: {active_color_name}  |  Tool: {active_tool}  |  Brush Size: {brush_size}px  |  Eraser: {eraser_size}px  |  Gesture: {gesture}"
        cv2.putText(frame, status_text, (55, (bottom_y1 + bottom_y2)//2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, tc["text"], 1, cv2.LINE_AA)
        
        # Build Hotkey Instruction Info (Right aligned)
        instructions = "Controls - Palm: Cursor | Index: Draw | 2 Fingers: Eraser | Fist: Pause | Thumb-Up: Clear | Peace: Save"
        text_size = cv2.getTextSize(instructions, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
        rx = self.width - 25 - text_size[0]
        cv2.putText(frame, instructions, (rx, (bottom_y1 + bottom_y2)//2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tc["text"], 1, cv2.LINE_AA)

        # Drawing recording indicator
        if is_recording:
            cv2.circle(frame, (rx - 20, (bottom_y1 + bottom_y2)//2), 5, (59, 76, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, "REC", (rx - 45, (bottom_y1 + bottom_y2)//2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (59, 76, 255), 1, cv2.LINE_AA)
