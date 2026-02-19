import customtkinter as ctk
import cv2
from PIL import Image
import os
import mediapipe as mp
import time
from main import ActionExecutor
import tensorflow as tf
from AppKit import NSWorkspace
import numpy as np
from CTkMessagebox import CTkMessagebox
import pandas as pd
import threading
from sklearn.ensemble import RandomForestClassifier
import json
import pickle


def draw_wrist_timer(frame, hand_landmarks, executor):

    if not hand_landmarks:
        return frame

    gesture = executor.pending_gesture
    if (
        gesture == "HOVER"
        or gesture == "NONE"
        or gesture == "---"
        or gesture == "--"
        or executor.is_confirmed
    ):
        return frame

    required_time = executor.confirmation_thresholds.get(gesture, 0.5)
    if required_time <= 0.5:
        return frame

    start_time = getattr(executor, "timer_start", time.time())
    time_held = time.time() - start_time
    progress = min(time_held / required_time, 1.0)

    h, w, c = frame.shape
    wrist = hand_landmarks[0]
    cx, cy = int(wrist.x * w), int(wrist.y * h)
    radius = 50
    center = (cx, cy)
    cv2.circle(frame, center, radius, (80, 80, 80), 4)
    angle = int(progress * 360)
    cv2.ellipse(frame, center, (radius, radius), -90, 0, angle, (0, 255, 255), 4)
    cv2.putText(
        frame,
        f"Locking: {gesture}",
        (cx - 50, cy - 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )

    return frame


class SideBar(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.status_label = "LIVE"
        self.status_label_color_dict = {
            "READY": "#ABB2B9",
            "LIVE": "#2ECC71",
            "RECORD": "#E74C3C",
            "TRAINING": "#F1C40F",
            "ERROR": "#E67E22",
        }

        mini_icon = ctk.CTkImage(
            Image.open("./utils/images/mini_mode_button_light_image.png"), size=(20, 20)
        )
        add_button_icon = ctk.CTkImage(
            Image.open("./utils/images/add_button.png"), size=(20, 20)
        )
        delete_button_icon = ctk.CTkImage(
            Image.open("./utils/images/delete_button.png"), size=(20, 20)
        )
        edit_button_icon = ctk.CTkImage(
            Image.open("./utils/images/edit_button_icon.png")
        )

        self.grid_columnconfigure(0, weight=1)

        self.main_label = ctk.CTkLabel(
            self,
            text="VisionControl",
            font=ctk.CTkFont(family="Arial", size=24, weight="bold"),
        )
        self.main_label.grid(row=0, column=0, pady=(20, 10))
        self.dialog_open = False

        self.top_line = ctk.CTkFrame(self, height=2, fg_color="gray25")
        self.top_line.grid(row=1, column=0, sticky="ew", padx=20, pady=5)

        self.status_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.status_frame.grid(row=2, column=0, pady=(20, 20))

        self.led_dot = ctk.CTkLabel(
            self.status_frame,
            text="●",
            text_color=self.status_label_color_dict[self.status_label],
            font=ctk.CTkFont(family="Arial", size=40),
        )
        self.led_dot.grid(row=0, column=0, padx=(10, 5))

        self.status_label_name = ctk.CTkLabel(
            self.status_frame,
            text=f"System: {self.status_label}",
            text_color=self.status_label_color_dict[self.status_label],
            font=ctk.CTkFont(family="Arial", size=20, weight="bold", slant="italic"),
        )
        self.status_label_name.grid(row=0, column=1, pady=0)

        self.bottom_line = ctk.CTkFrame(self, height=2, fg_color="gray25")
        self.bottom_line.grid(row=3, column=0, sticky="ew", padx=20, pady=5)

        self.add_gesture_button = ctk.CTkButton(
            self,
            text="Add New Gesture",
            command=self.add_button_callback,
            image=add_button_icon,
            fg_color="#41a94e",
            hover_color="#2a6b32",
        )
        self.add_gesture_button.grid(
            row=4, column=0, pady=(20, 15), sticky="ew", padx=15
        )

        self.delete_gesture_button = ctk.CTkButton(
            self,
            text="- Delete Custom Gesture",
            command=self.delete_button_callback,
            fg_color="#e90000",
            hover_color="#d41111",
            image=delete_button_icon,
        )
        self.add_gesture_button.grid(
            row=4, column=0, pady=(20, 15), sticky="ew", padx=15
        )
        self.edit_gesture_button = ctk.CTkButton(
            self,
            text="Edit Gesture",
            command=self.edit_button_callback,
            image=edit_button_icon,
        )
        self.edit_gesture_button.grid(
            row=5, column=0, pady=(5, 15), sticky="ew", padx=15
        )
        self.delete_gesture_button.grid(
            row=6, column=0, pady=(5, 15), sticky="ew", padx=15
        )

        self.bottom_line2 = ctk.CTkFrame(self, height=2, fg_color="gray25")
        self.bottom_line2.grid(row=7, column=0, sticky="ew", padx=20, pady=(15, 15))

        self.mini_mode_button = ctk.CTkButton(
            self,
            text=" Mini Mode ",
            command=self.mini_mode_button_callback,
            fg_color="#606060",
            image=mini_icon,
            hover_color="#404040",
        )
        self.mini_mode_button.grid(row=7, column=0, pady=(55, 15), sticky="ew", padx=15)
        # self.bottom_line3 = ctk.CTkFrame(self, height=2, fg_color="gray25")
        # self.bottom_line3.grid(row=9, column=0, sticky="ew", padx=20, pady=(5, 15))
        self.switch_toggle = ctk.CTkSwitch(self, text="Enable OS Control")
        self.switch_toggle.grid(row=10, column=0, pady=(15, 15))

    def add_button_callback(self):
        dialog = ctk.CTkInputDialog(
            text="Enter name of the new gesture: ", title="Add Custom Gesture"
        )
        gesture_name = dialog.get_input()

        if gesture_name:
            gesture_name = gesture_name.strip().upper()
            self.master.new_gesture_name = gesture_name
            self.master.recorded_samples = []
            self.master.is_recording = True

            self.status_label = "RECORD"
            self.led_dot.configure(text_color=self.status_label_color_dict["RECORD"])
            self.status_label_name.configure(
                text=f"System: RECORD",
                text_color=self.status_label_color_dict["RECORD"],
            )

    def delete_button_callback(self):
        self.master.dialog_open = True
        delete_win = ctk.CTkToplevel(self)
        delete_win.title("Delete Gesture")
        delete_win.geometry("400x250")

        def close_window():
            self.master.dialog_open = False
            delete_win.destroy()

        delete_win.protocol("WM_DELETE_WINDOW", close_window)

        title_label = ctk.CTkLabel(
            delete_win,
            text="Delete Custom Gesture",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        title_label.pack(pady=(20, 10))
        custom_gestures_list = []
        if self.master.custom_model is not None:
            custom_gestures_list = list(self.master.custom_model.classes_)
            if "NOISE" in custom_gestures_list:
                custom_gestures_list.remove("NOISE")

        if len(custom_gestures_list) == 0:
            msg_label = ctk.CTkLabel(
                delete_win, text="No Custom Gestures Found to Delete."
            )
            msg_label.pack(pady=20)
            close_btn = ctk.CTkButton(delete_win, text="Close", command=close_window)
            close_btn.pack(pady=10)
            return

        description_label = ctk.CTkLabel(
            delete_win, text="Choose a custom gesture to delete:"
        )
        description_label.pack(pady=(10, 5))

        deletion_menu = ctk.CTkComboBox(delete_win, values=custom_gestures_list)

        deletion_menu.set("Select a Gesture")
        deletion_menu.pack(pady=10)
        delete_win.lift()
        delete_win.focus()

        def save_delete_command():
            gesture_to_delete = deletion_menu.get()
            close_window()
            self.master.delete_custom_gesture(gesture_to_delete)

        save_delete = ctk.CTkButton(
            delete_win,
            text="Delete Gesture",
            fg_color="#E74C3C",
            hover_color="#C0392B",
            command=save_delete_command,
        )
        save_delete.pack(pady=(20, 20))

        def close_window():
            self.master.dialog_open = False
            delete_win.destroy()

        delete_win.protocol("WM_DELETE_WINDOW", close_window)

        def save_delete_command():
            gesture_to_delete = deletion_menu.get()
            delete_win.destroy()
            close_window()
            self.master.delete_custom_gesture(gesture_to_delete)

        save_delete = ctk.CTkButton(
            delete_win,
            text="Delete Gesture",
            fg_color="#E74C3C",
            hover_color="#C0392B",
            command=save_delete_command,
        )
        save_delete.pack(pady=(20, 20))

    def edit_button_callback(self):
        self.master.dialog_open = True
        edit_win = ctk.CTkToplevel(self)
        edit_win.title("Edit Gesture")
        edit_win.geometry("500x350")
        edit_win.lift()
        edit_win.focus()

        title_label = ctk.CTkLabel(
            edit_win,
            text="Edit Gestures: ",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        edit_win.grid_columnconfigure(0, weight=1)
        title_label.grid(column=0, row=0, pady=20)

        availible_gestures = list(self.master.controller.bindings.keys())
        availible_actions = list(self.master.controller.action_library.keys())
        availible_actions.insert(0, "NONE")
        replace_gesture_label = ctk.CTkLabel(
            edit_win,
            text="1. Choose Gesture to Replace: ",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        replace_gesture_label.grid(column=0, row=1, pady=20)
        # edit_win.grid_columnconfigure(1, weight=1)
        gesture_menu = ctk.CTkOptionMenu(edit_win, values=availible_gestures)
        gesture_menu.grid(padx=10, row=1, column=1)
        if (
            hasattr(self.master, "last_added_gesture")
            and self.master.last_added_gesture
        ):
            if self.master.last_added_gesture in availible_gestures:
                gesture_menu.set(self.master.last_added_gesture)
                self.master.last_added_gesture = None

        apply_action_label = ctk.CTkLabel(
            edit_win,
            text="2. Apply this action to:",
            font=ctk.CTkFont(size=20, weight="bold"),
        )

        apply_action_label.grid(column=0, row=2, pady=20)
        app_menu = ctk.CTkComboBox(
            edit_win,
            values=["Global"]
            + [
                app.localizedName()
                for app in NSWorkspace.sharedWorkspace().runningApplications()
                if app.activationPolicy() == 0
            ],
        )
        app_menu.grid(padx=10, row=2, column=1)
        action_perform_label = ctk.CTkLabel(
            edit_win,
            text="3. Action to Perform: ",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        action_perform_label.grid(column=0, row=3, pady=20)
        action_menu = ctk.CTkOptionMenu(edit_win, values=availible_actions)
        action_menu.grid(padx=10, row=3, column=1)

        def close_window():
            self.master.dialog_open = False
            edit_win.destroy()

        edit_win.protocol("WM_DELETE_WINDOW", close_window)

        def save_and_close():
            selected_gesture = gesture_menu.get()
            selected_app = app_menu.get()
            seleced_action = action_menu.get()

            self.master.controller.update_binding(
                selected_gesture, selected_app, seleced_action
            )

            edit_win.destroy()
            close_window()
            CTkMessagebox(
                title="Edited Successfully",
                message="The Action was successfully Updated.",
                icon="check",
                option_1="Okay",
            )

        save_btn = ctk.CTkButton(
            edit_win,
            text="Save Edited Gesture",
            command=save_and_close,
        )
        save_btn.grid(pady=(30, 20))

    def mini_mode_button_callback(self):
        self.master.enter_mini_mode()

    def setting_button_callback(self):
        print("Setting Button Clicked!")


class VideoView(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        self.video_label = ctk.CTkLabel(
            self,
            text="[ CAMERA STANDBY ]",
            font=ctk.CTkFont(family="Arial", size=20, weight="bold"),
            fg_color="gray10",
            corner_radius=10,
        )
        self.video_label.grid(row=0, column=0, padx=15, pady=(15, 0), sticky="nsew")

        self.hud_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.hud_frame.grid(row=1, column=0, pady=(10, 20))

        self.prediction_hud = ctk.CTkLabel(
            self.hud_frame,
            text="DETECTED: NONE",
            font=ctk.CTkFont(family="Arial", size=28, weight="bold"),
            text_color="#2ECC71",
        )
        self.prediction_hud.grid(row=0, column=0, padx=20)

        self.action_hud = ctk.CTkLabel(
            self.hud_frame,
            text="Action: --",
            font=ctk.CTkFont(family="Arial", size=18, slant="italic"),
            text_color="gray60",
        )
        self.action_hud.grid(row=1, column=0)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("VisionControl")
        self.geometry("900x620")

        self.commands_frame = SideBar(self, width=250, corner_radius=15)
        self.commands_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.commands_frame.grid_propagate(False)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)

        self.video_frame = VideoView(self, corner_radius=15, fg_color="gray15")
        self.video_frame.grid(row=0, column=1, padx=(0, 10), pady=10, sticky="nsew")
        self.cap = cv2.VideoCapture(1)

        self.model = tf.keras.models.load_model(
            "./utils/models/best_gesture_model_final_best.keras"
        )
        self.controller = ActionExecutor()

        self.MAIN_MAP = {
            0: "HOVER",
            1: "POINT",
            2: "LEFT_CLICK",
            3: "RIGHT_CLICK",
            4: "PEACE",
            5: "OPEN_PALM",
            6: "FIST",
            7: "THUMB_UP",
            8: "THUMB_DOWN",
            9: "HITCHHIKER",
            10: "SHAKA",
            11: "L_SHAPE",
            12: "OK_SIGN",
            13: "ROCK_ON",
        }

        self.is_recording = False
        self.recorded_samples = []
        self.new_gesture_name = ""
        self.target_samples = 300
        self.custom_model_path = "./utils/models/custom_gestures_rf_model.pkl"
        self.custom_data_path = "./utils/data/custom_gestures_data.csv"
        self.map_file_path = "./utils/settings/custom_map_file.json"
        self.last_added_gesture = None
        self.is_mini_mode = False
        self.mini_window = None

        if os.path.exists(self.map_file_path):
            with open(self.map_file_path, "r") as f:
                saved_map = json.load(f)
                for key, value in saved_map.items():
                    self.MAIN_MAP[int(key)] = value
            print("Custom MAP Loaded")

        if os.path.exists(self.custom_model_path):
            with open(self.custom_model_path, "rb") as f:
                self.custom_model = pickle.load(f)
            print("Custom Gestures Model Loaded")
        else:
            self.custom_model = None

        self.is_tracking_swipe = False
        self.swipe_start_x = 0
        self.swipe_start_y = 0

        base_options = mp.tasks.BaseOptions(
            model_asset_path="./utils/hand_landmarker.task"
        )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.handlandmarker = mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
        self.mp_drawing = mp.tasks.vision.drawing_utils
        self.mp_hands = mp.tasks.vision.HandLandmarksConnections
        self.mp_drawing_styles = mp.tasks.vision.drawing_styles
        self.custom_dots = self.mp_drawing.DrawingSpec(
            color=(46, 204, 113), thickness=-1, circle_radius=10
        )
        self.custom_lines = self.mp_drawing.DrawingSpec(
            color=(46, 204, 113), thickness=5
        )

        self.update_camera_feed()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def train_new_model(self):
        new_recorded_gestures = pd.DataFrame(self.recorded_samples)
        new_recorded_gestures.insert(0, "label", self.new_gesture_name)

        if not os.path.exists(self.custom_data_path):
            self.after(
                0,
                lambda: CTkMessagebox(
                    title="Error",
                    message="custom_gestures_data.csv not found! You must provide baseline NOISE data.",
                    icon="cancel",
                ),
            )
            self.after(0, self.cancel_recording)
            return

        existing_data = pd.read_csv(self.custom_data_path)
        new_recorded_gestures.columns = existing_data.columns
        test_training_data = pd.concat(
            [existing_data, new_recorded_gestures], ignore_index=True
        )
        y = test_training_data["label"].values
        X = test_training_data.drop("label", axis=1).values
        rf_model = RandomForestClassifier(
            n_estimators=100, random_state=27, oob_score=True
        )
        rf_model.fit(X=X, y=y)
        accuracy = rf_model.oob_score_
        print(f"Model OOB SCORE is {accuracy:.2f}")

        if accuracy < 0.85:
            self.after(
                0,
                lambda: CTkMessagebox(
                    title="Poor Gesture Quality",
                    message=f"Accuracy was only {accuracy*100:.1f}%.\nThis gesture looks too similar to existing ones. Please try a more unique hand shape!",
                    icon="warning",
                ),
            )
            self.after(0, self.cancel_recording)
            return

        else:
            test_training_data.to_csv(self.custom_data_path, index=False)
            new_class_id = max(self.MAIN_MAP.keys()) + 1
            self.MAIN_MAP[new_class_id] = self.new_gesture_name

            with open(self.map_file_path, "w") as f:
                json.dump(self.MAIN_MAP, f, indent=4)
            with open(self.custom_model_path, "wb") as f:
                pickle.dump(rf_model, f)

            self.custom_model = rf_model
            if hasattr(self.controller, "register_new_gesture"):
                self.controller.register_new_gesture(self.new_gesture_name)

            self.last_added_gesture = self.new_gesture_name
            self.after(0, self.reset_to_live)

    def enter_mini_mode(self):
        self.is_mini_mode = True
        self.withdraw()

        self.mini_window = ctk.CTkToplevel(self)
        self.mini_window.overrideredirect(True)
        self.mini_window.title("Mini Mode")
        self.mini_window.geometry("250x120-0-0")
        self.mini_window.attributes("-topmost", True)
        self.mini_window.resizable(False, False)
        self.mini_prediction_hud = ctk.CTkLabel(
            self.mini_window,
            text="DETECTED: NONE",
            font=ctk.CTkFont(family="Arial", size=16, weight="bold"),
            text_color="#2ECC71",
        )
        self.mini_prediction_hud.pack(pady=(15, 5))
        self.mini_action_hud = ctk.CTkLabel(
            self.mini_window,
            text="Action: --",
            font=ctk.CTkFont(family="Arial", size=14, slant="italic"),
            text_color="gray60",
        )
        self.mini_action_hud.pack(pady=5)
        expand_btn = ctk.CTkButton(
            self.mini_window,
            text="Expand ⤢",
            width=120,
            height=28,
            fg_color="#404040",
            hover_color="#606060",
            command=self.exit_mini_mode,
        )
        expand_btn.pack(pady=(5, 10))
        self.mini_window.protocol("WM_DELETE_WINDOW", self.exit_mini_mode)

    def exit_mini_mode(self):
        self.is_mini_mode = False
        if self.mini_window:
            self.mini_window.destroy()
        self.deiconify()

    def reset_to_live(self):
        self.commands_frame.status_label = "LIVE"
        self.commands_frame.led_dot.configure(
            text_color=self.commands_frame.status_label_color_dict["LIVE"]
        )
        self.commands_frame.status_label_name.configure(
            text="System: LIVE",
            text_color=self.commands_frame.status_label_color_dict["LIVE"],
        )

        msg = CTkMessagebox(
            title="Success",
            message=f"Successfully learned '{self.new_gesture_name}'!\n\nWould you like to assign an action to it now?",
            icon="question",
            option_1="Yes",
            option_2="Later",
        )

        if msg.get() == "Yes":
            self.commands_frame.edit_button_callback()

    def cancel_recording(self):
        self.commands_frame.status_label = "LIVE"
        self.commands_frame.led_dot.configure(
            text_color=self.commands_frame.status_label_color_dict["LIVE"]
        )
        self.commands_frame.status_label_name.configure(
            text="System: LIVE",
            text_color=self.commands_frame.status_label_color_dict["LIVE"],
        )

    def delete_custom_gesture(self, gesture_name):
        keys_to_delete = []
        for k, v in self.MAIN_MAP.items():
            if v == gesture_name:
                keys_to_delete.append(k)
        for k in keys_to_delete:
            del self.MAIN_MAP[k]

        with open(self.map_file_path, "w") as f:
            json.dump(self.MAIN_MAP, f, indent=4)

        df = pd.read_csv(self.custom_data_path)
        df = df[df["label"] != gesture_name]
        df.to_csv(self.custom_data_path, index=False)
        model_unique_labels = df["label"].unique()
        if len(model_unique_labels) <= 1:
            self.custom_model = None
            if os.path.exists(self.custom_model_path):
                os.remove(self.custom_model_path)
        else:
            y = df["label"].values
            X = df.drop("label", axis=1).values
            rf_model = RandomForestClassifier(
                n_estimators=100, random_state=27, oob_score=True
            )
            rf_model.fit(X, y)
            self.custom_model = rf_model

            with open(self.custom_model_path, "wb") as f:
                pickle.dump(rf_model, f)

        if hasattr(self.controller, "delete_gesture"):
            self.controller.delete_gesture(gesture_name)

        CTkMessagebox(
            title="Deleted Successfully",
            message=f"The Custom Gesture {gesture_name} was Deleted Successfully!",
            icon="check",
            option_1="Okay",
        )

    def update_camera_feed(self):
        ret, frame = self.cap.read()

        if getattr(self, "dialog_open", False):
            self.after(15, self.update_camera_feed)
            return

        if ret:
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            frame_timestamp_ms = int(time.time() * 1000)
            results = self.handlandmarker.detect_for_video(mp_image, frame_timestamp_ms)

            gesture_name = "HOVER"
            display_text = "---"
            hand_lms = None

            if results.hand_landmarks and results.handedness:
                target_hand_idx = -1
                for idx, handedness in enumerate(results.handedness):
                    if handedness[0].category_name == "Left":
                        target_hand_idx = idx
                        break
                if target_hand_idx != -1:
                    hand_lms = results.hand_landmarks[target_hand_idx]
                    self.mp_drawing.draw_landmarks(
                        frame_rgb,
                        hand_lms,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.custom_dots,
                        self.custom_lines,
                    )

                    features = []
                    for lm in hand_lms:
                        features.extend([lm.x, lm.y, lm.z])

                    if self.is_recording:
                        self.recorded_samples.append(features)
                        progress = len(self.recorded_samples)
                        self.video_frame.prediction_hud.configure(
                            text=f"RECORD: {progress}/{self.target_samples}",
                            text_color="#E74C3C",
                        )
                        self.video_frame.action_hud.configure(
                            text=f"Hold hand steady for '{self.new_gesture_name}'"
                        )
                        if progress >= self.target_samples:
                            self.is_recording = False
                            self.commands_frame.status_label = "TRAINING"
                            self.commands_frame.led_dot.configure(
                                text_color=self.commands_frame.status_label_color_dict[
                                    "TRAINING"
                                ]
                            )
                            self.commands_frame.status_label_name.configure(
                                text="System: TRAINING",
                                text_color=self.commands_frame.status_label_color_dict[
                                    "TRAINING"
                                ],
                            )
                            threading.Thread(
                                target=self.train_new_model, daemon=True
                            ).start()
                    else:
                        feature_arr = np.array(features).reshape(1, -1)
                        custom_gesture_detected = False

                        if self.custom_model is not None:
                            rf_preds = self.custom_model.predict_proba(feature_arr)[0]
                            rf_pred_gesture = self.custom_model.classes_[
                                np.argmax(rf_preds)
                            ]
                            rf_confidence = np.max(rf_preds)
                            if rf_pred_gesture != "NOISE" and rf_confidence > 0.75:
                                display_text = rf_pred_gesture
                                gesture_name = rf_pred_gesture
                                custom_gesture_detected = True

                        if not custom_gesture_detected:
                            preds = self.model.predict(feature_arr, verbose=0)[0]
                            class_id = np.argmax(preds)
                            confidence = preds[class_id]

                            if confidence > 0.8:
                                gesture_name = self.MAIN_MAP.get(class_id, "HOVER")
                                if gesture_name == "HOVER":
                                    display_text = "---"
                                else:
                                    display_text = gesture_name

            if not self.is_recording:
                self.video_frame.prediction_hud.configure(
                    text=f"DETECTED: {display_text}",
                    text_color="#2ECC71",
                )

                detected_text = f"DETECTED: {display_text}"

                if self.commands_frame.switch_toggle.get() == 1:
                    self.controller.execute_gesture(gesture_name, hand_lms)
                    if gesture_name == "HOVER":
                        display_text = "---"
                    else:
                        display_text = f"Action: {gesture_name}"
                        frame_rgb = draw_wrist_timer(
                            frame_rgb, hand_lms, self.controller
                        )
                else:
                    self.controller.execute_gesture("HOVER", None)
                    display_text = "Action: System Paused"

                if not self.is_mini_mode:
                    self.video_frame.prediction_hud.configure(
                        text=detected_text, text_color="#2ECC71"
                    )
                    self.video_frame.action_hud.configure(text=display_text)
                else:
                    if self.mini_window and self.mini_window.winfo_exists():
                        self.mini_prediction_hud.configure(text=detected_text)
                        self.mini_action_hud.configure(text=display_text)

            img = Image.fromarray(frame_rgb)
            ctk_image = ctk.CTkImage(light_image=img, size=(600, 450))
            self.video_frame.video_label.configure(image=ctk_image, text="")

            self.after(15, self.update_camera_feed)

    def on_closing(self):
        if self.cap.isOpened():
            self.cap.release()
        self.destroy()


print("Starting App")
app = App()
app.mainloop()
