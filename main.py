import pyautogui
import numpy as np
import time
from AppKit import NSWorkspace
import json
import os


class ActionExecutor:
    def __init__(self):
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.01

        self.user_bindings_settings_file = "./utils/settings/user_bindings.json"

        self.last_gesture = "HOVER"
        self.last_action_time = 0
        self.cooldown = 0.8

        self.pending_gesture = "HOVER"
        self.start_timer = 0
        self.is_confirmed = False

        self.is_cmd_held = False
        self.is_ctrl_held = False
        self.scroll_anchor_y = None
        self.tab_cycle_time = 0

        self.confirmation_thresholds = {
            "POINT": 0,
            "LEFT_CLICK": 0.3,
            "RIGHT_CLICK": 0.3,
            "PEACE": 1.0,
            "OPEN_PALM": 1,
            "FIST": 0.75,
            "THUMB_UP": 0,
            "THUMB_DOWN": 0,
            "HITCHHIKER": 0.75,
            "SHAKA": 0.75,
            "L_SHAPE": 2,
            "OK_SIGN": 1.0,
            "ROCK_ON": 0.75,
        }

        self.bindings = {
            "OPEN_PALM": {"global": "ESCAPE", "app_specific": {}},
            "PEACE": {"global": "SCREENSHOT", "app_specific": {}},
            "SHAKA": {
                "global": "HIDE_WINDOWS",
                "app_specific": {"Google Chrome": "CLOSE_TAB", "Firefox": "CLOSE_TAB"},
            },
            "RIGHT_CLICK": {"global": "WORKSPACE_RIGHT", "app_specific": {}},
            "LEFT_CLICK": {"global": "WORKSPACE_LEFT", "app_specific": {}},
            "FIST": {
                "global": "",
                "app_specific": {
                    "Google Chrome": "REOPEN_OLD_TAB",
                    "Firefox": "REOPEN_OLD_TAB",
                    "zoom.us": "MUTE_MIC",
                },
            },
            "ROCK_ON": {"global": "PLAY_PAUSE", "app_specific": {}},
            "L_SHAPE": {"global": "LOGOUT", "app_specific": {}},
            "THUMB_UP": {"global": "INCREASE_VOLUME", "app_specific": {}},
            "THUMB_DOWN": {"global": "DECREASE_VOLUME", "app_specific": {}},
            "OK_SIGN": {
                "global": "TOGGLE_FULLSCREEN",
                "app_specific": {},
            },
        }

        self.action_library = {
            "ESCAPE": lambda: pyautogui.press("escape"),
            "SCREENSHOT": lambda: pyautogui.hotkey("command", "shift", "3"),
            "HIDE_WINDOWS": lambda: pyautogui.hotkey("command", "h"),
            "CLOSE_TAB": lambda: pyautogui.hotkey("command", "w"),
            "WORKSPACE_RIGHT": lambda: pyautogui.hotkey("ctrl", "right"),
            "WORKSPACE_LEFT": lambda: pyautogui.hotkey("ctrl", "left"),
            "REOPEN_OLD_TAB": lambda: pyautogui.hotkey("command", "shift", "t"),
            "MUTE_MIC": lambda: pyautogui.hotkey("command", "shift", "a"),
            "PLAY_PAUSE": lambda: pyautogui.press("KEYTYPE_PLAY"),
            "LOGOUT": lambda: pyautogui.hotkey("ctrl", "command", "q"),
            "DECREASE_VOLUME": lambda: pyautogui.press("KEYTYPE_SOUND_DOWN"),
            "INCREASE_VOLUME": lambda: pyautogui.press("KEYTYPE_SOUND_UP"),
            "TOGGLE_FULLSCREEN": lambda: pyautogui.hotkey("ctrl", "command", "f"),
        }

        self.cooldown_library = {
            "ESCAPE": 0.8,
            "SCREENSHOT": 1.5,
            "HIDE_WINDOWS": 0.8,
            "CLOSE_TAB": 1,
            "WORKSPACE_RIGHT": 0.8,
            "WORKSPACE_LEFT": 0.8,
            "REOPEN_OLD_TAB": 1,
            "MUTE_MIC": 1,
            "PLAY_PAUSE": 1,
            "LOGOUT": 0,
            "DECREASE_VOLUME": 0,
            "INCREASE_VOLUME": 0,
            "TOGGLE_FULLSCREEN": 1,
        }

        self.load_binding()

    def release_holds(self):
        if self.is_cmd_held:
            pyautogui.keyUp("command")
            self.is_cmd_held = False
        if self.is_ctrl_held:
            pyautogui.keyUp("ctrl")
            self.is_ctrl_held = False
        self.scroll_anchor_y = None

    def get_active_app(self):
        return NSWorkspace.sharedWorkspace().frontmostApplication().localizedName()

    def execute_gesture(self, gesture, handlms):
        current_time = time.time()
        active_app = self.get_active_app()
        if (
            gesture == "HOVER"
            or gesture == "NONE"
            or gesture == "---"
            or gesture == "--"
        ):
            self.release_holds()
            self.last_gesture = gesture
            self.pending_gesture = gesture
            self.is_confirmed = False
            return

        if gesture != self.pending_gesture:
            self.release_holds()
            self.pending_gesture = gesture
            self.timer_start = current_time
            self.is_confirmed = False
            return

        if self.is_confirmed == False:
            time_held = current_time - self.timer_start
            required_time = self.confirmation_thresholds.get(gesture, 0.5)

            if time_held >= required_time:
                self.is_confirmed = True
            else:
                return

        if gesture != self.last_gesture:
            self.release_holds()

        if gesture == "POINT":
            if handlms:
                current_y = handlms[0].y
                if self.scroll_anchor_y is None:
                    self.scroll_anchor_y = current_y
                else:
                    delta_y = current_y - self.scroll_anchor_y
                    if abs(delta_y) > 0.05:
                        scroll_amt = int(-delta_y * 125)
                        pyautogui.scroll(scroll_amt)
            self.last_gesture = gesture
            return

        elif gesture == "HITCHHIKER":
            if not self.is_cmd_held:
                pyautogui.keyDown("command")
                self.is_cmd_held = True
                self.tab_cycle_time = current_time
            else:
                if (current_time - self.tab_cycle_time) > 0.6:
                    pyautogui.press("tab")
                    self.tab_cycle_time = current_time
            self.last_gesture = gesture
            return

        elif gesture == "OK_SIGN":
            if active_app == "Google Chrome" or active_app == "Firefox":
                if not self.is_ctrl_held:
                    pyautogui.keyDown("ctrl")
                    self.is_ctrl_held = True
                    self.tab_cycle_time = current_time
                else:
                    if (current_time - self.tab_cycle_time) > 0.8:
                        pyautogui.press("tab")
                        self.tab_cycle_time = current_time
                self.last_gesture = gesture
                return

        if (
            gesture == self.last_gesture
            and (current_time - self.last_action_time) < self.cooldown
        ):
            return

        if gesture in self.bindings:
            gesture_config = self.bindings[gesture]
            action_name = "NONE"

            if active_app in gesture_config.get("app_specific", {}):
                action_name = gesture_config["app_specific"][active_app]

            elif "global" in gesture_config:
                action_name = gesture_config["global"]

            if action_name in self.action_library:
                self.action_library[action_name]()
                self.last_action_time = current_time
                self.is_confirmed = False
                self.cooldown = self.cooldown_library.get(action_name, 0.8)

        self.last_gesture = gesture

    def delete_gesture(self, gesture_name):
        if gesture_name in self.bindings:
            del self.bindings[gesture_name]

        if gesture_name in self.confirmation_thresholds:
            del self.confirmation_thresholds[gesture_name]

        self.save_binding()

    def load_binding(self):
        if os.path.exists(self.user_bindings_settings_file):
            with open(self.user_bindings_settings_file, "r") as f:
                saved_bindings = json.load(f)
                self.bindings.update(saved_bindings)
            print("Loaded user's saved binding settings")

    def register_new_gesture(self, gesture_name, default_threshold=0.5):
        if gesture_name not in self.confirmation_thresholds:
            self.confirmation_thresholds[gesture_name] = default_threshold
        if gesture_name not in self.bindings:
            self.bindings[gesture_name] = {"global": "NONE", "app_specific": {}}
        self.save_binding()

    def save_binding(self):
        with open(self.user_bindings_settings_file, "w") as f:
            json.dump(self.bindings, f, indent=4)
        print("Saved the user's binding file")

    def update_binding(self, gesture, scope, action_name):
        if gesture not in self.bindings:
            self.bindings[gesture] = {"global": "NONE", "app_specific": {}}

        if action_name != "NONE":
            for other_gesture, config in self.bindings.items():
                if other_gesture == gesture:
                    continue

                if scope.lower() == "global":
                    if config.get("global") == action_name:
                        self.bindings[other_gesture]["global"] = "NONE"
                        print(f"Unbound {action_name} from {other_gesture} (Global)")
                else:
                    if config.get("app_specific", {}).get(scope) == action_name:
                        self.bindings[other_gesture]["app_specific"][scope] = "NONE"
                        print(f"Unbound {action_name} from {other_gesture} ({scope})")

        if scope.lower() == "global":
            self.bindings[gesture]["global"] = action_name
        else:
            self.bindings[gesture]["app_specific"][scope] = action_name
        self.save_binding()
