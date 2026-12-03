import os
import webbrowser
import customtkinter as ctk
from typing import Callable, Tuple
import cv2
from modules.gpu_processing import gpu_cvt_color, gpu_resize, gpu_flip
from PIL import Image, ImageOps
import time
import json
import queue
import threading
import modules.globals
import modules.metadata
from modules.face_analyser import (
    get_one_face,
    detect_one_face_fast,
    ensure_landmarks,
    get_many_faces,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    add_blank_map,
    has_valid_map,
    simplify_maps,
    FaceTracker,
)
from modules.capturer import get_video_frame, get_video_frame_total
from modules.processors.frame.core import get_frame_processors_modules
from modules.utilities import (
    is_image,
    is_video,
    resolve_relative_path,
    has_image_extension,
)
from modules.video_capture import VideoCapturer
from modules.gettext import LanguageManager
import platform

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

ROOT = None
POPUP = None
POPUP_LIVE = None
ROOT_HEIGHT = 870
ROOT_WIDTH = 600

PREVIEW = None
PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 960
PREVIEW_DEFAULT_HEIGHT = 540

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = (740,)
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = (890,)
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_MAX_HEIGHT = 100
MAPPER_PREVIEW_MAX_WIDTH = 100

DEFAULT_BUTTON_WIDTH = 200
DEFAULT_BUTTON_HEIGHT = 40

RECENT_DIRECTORY_SOURCE = None
RECENT_DIRECTORY_TARGET = None
RECENT_DIRECTORY_OUTPUT = None

_ = None
preview_label = None
preview_slider = None
source_label = None
target_label = None
status_label = None
popup_status_label = None
popup_status_label_live = None
source_label_dict = {}
source_label_dict_live = {}
target_label_dict_live = {}

img_ft, vid_ft = modules.globals.file_types

CAMERA_VARIABLE = None
CAMERA_INDICES = None
CAMERA_NAMES = None
WEBCAM_STOP_EVENT = None


def init(start: Callable[[], None], destroy: Callable[[], None], lang: str) -> ctk.CTk:
    global ROOT, PREVIEW, _

    lang_manager = LanguageManager(lang)
    _ = lang_manager._
    ROOT = create_root(start, destroy)
    ROOT.after(100, _drain_status_queue)
    PREVIEW = create_preview(ROOT)

    return ROOT


def save_switch_states():
    switch_states = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": False,
    }
    with open("switch_states.json", "w") as f:
        json.dump(switch_states, f)


def load_switch_states():
    import sys
    try:
        with open("switch_states.json", "r") as f:
            switch_states = json.load(f)
        
        cli_args = sys.argv
        if not any(arg in cli_args for arg in ["--keep-fps"]):
            modules.globals.keep_fps = switch_states.get("keep_fps", True)
        if not any(arg in cli_args for arg in ["--keep-audio"]):
            modules.globals.keep_audio = switch_states.get("keep_audio", True)
        if not any(arg in cli_args for arg in ["--keep-frames"]):
            modules.globals.keep_frames = switch_states.get("keep_frames", False)
        if not any(arg in cli_args for arg in ["--many-faces"]):
            modules.globals.many_faces = switch_states.get("many_faces", False)
        if not any(arg in cli_args for arg in ["--map-faces"]):
            modules.globals.map_faces = switch_states.get("map_faces", False)
        modules.globals.poisson_blend = switch_states.get("poisson_blend", False)
        modules.globals.color_correction = switch_states.get("color_correction", True)
        if not any(arg in cli_args for arg in ["--nsfw-filter"]):
            modules.globals.nsfw_filter = switch_states.get("nsfw_filter", False)
        if not any(arg in cli_args for arg in ["--live-mirror"]):
            modules.globals.live_mirror = switch_states.get("live_mirror", False)
        if not any(arg in cli_args for arg in ["--live-resizable"]):
            modules.globals.live_resizable = switch_states.get("live_resizable", False)
        if not any(arg in cli_args for arg in ["--frame-processor"]):
            modules.globals.fp_ui = switch_states.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = switch_states.get("show_fps", False)
        if not any(arg in cli_args for arg in ["--mouth-mask"]):
            modules.globals.mouth_mask = switch_states.get("mouth_mask", False)
        modules.globals.show_mouth_mask_box = False
        # swapper_model is intentionally NOT restored from switch_states: the
        # app always starts with the default (simswap) unless --swapper-model
        # is passed; the dropdown choice applies to the current session only.
    except FileNotFoundError:
        # If the file doesn't exist, use default values
        pass


def create_root(start: Callable[[], None], destroy: Callable[[], None]) -> ctk.CTk:
    global source_label, target_label, status_label, show_fps_switch

    load_switch_states()

    ctk.deactivate_automatic_dpi_awareness()
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme(resolve_relative_path("ui.json"))

    root = ctk.CTk()
    root.minsize(ROOT_WIDTH, ROOT_HEIGHT)
    root.title(
        f"{modules.metadata.name} {modules.metadata.version}"
    )
    root.configure()
    root.protocol("WM_DELETE_WINDOW", lambda: destroy())

    source_label = ctk.CTkLabel(root, text=None)
    source_label.place(relx=0.1, rely=0.01, relwidth=0.275, relheight=0.20)

    target_label = ctk.CTkLabel(root, text=None)
    target_label.place(relx=0.6, rely=0.01, relwidth=0.275, relheight=0.20)

    select_face_button = ctk.CTkButton(
        root, text=_("Select a face"), cursor="hand2", command=lambda: select_source_path()
    )
    select_face_button.place(relx=0.1, rely=0.22, relwidth=0.3, relheight=0.06)

    swap_faces_button = ctk.CTkButton(
        root, text="↔", cursor="hand2", command=lambda: swap_faces_paths()
    )
    swap_faces_button.place(relx=0.45, rely=0.22, relwidth=0.1, relheight=0.06)

    select_target_button = ctk.CTkButton(
        root,
        text=_("Select a target"),
        cursor="hand2",
        command=lambda: select_target_path(),
    )
    select_target_button.place(relx=0.6, rely=0.22, relwidth=0.3, relheight=0.06)

    keep_fps_value = ctk.BooleanVar(value=modules.globals.keep_fps)
    keep_fps_checkbox = ctk.CTkSwitch(
        root,
        text=_("Keep fps"),
        variable=keep_fps_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "keep_fps", keep_fps_value.get()),
            save_switch_states(),
        ),
    )
    keep_fps_checkbox.place(relx=0.1, rely=0.35)

    keep_frames_value = ctk.BooleanVar(value=modules.globals.keep_frames)
    keep_frames_switch = ctk.CTkSwitch(
        root,
        text=_("Keep frames"),
        variable=keep_frames_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "keep_frames", keep_frames_value.get()),
            save_switch_states(),
        ),
    )
    keep_frames_switch.place(relx=0.1, rely=0.40)

    keep_audio_value = ctk.BooleanVar(value=modules.globals.keep_audio)
    keep_audio_switch = ctk.CTkSwitch(
        root,
        text=_("Keep audio"),
        variable=keep_audio_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "keep_audio", keep_audio_value.get()),
            save_switch_states(),
        ),
    )
    keep_audio_switch.place(relx=0.6, rely=0.35)

    many_faces_value = ctk.BooleanVar(value=modules.globals.many_faces)
    many_faces_switch = ctk.CTkSwitch(
        root,
        text=_("Many faces"),
        variable=many_faces_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "many_faces", many_faces_value.get()),
            save_switch_states(),
        ),
    )
    many_faces_switch.place(relx=0.6, rely=0.40)

    color_correction_value = ctk.BooleanVar(value=modules.globals.color_correction)
    color_correction_switch = ctk.CTkSwitch(
        root,
        text=_("Fix Blueish Cam"),
        variable=color_correction_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "color_correction", color_correction_value.get()),
            save_switch_states(),
        ),
    )
    color_correction_switch.place(relx=0.6, rely=0.45)

    #    nsfw_value = ctk.BooleanVar(value=modules.globals.nsfw_filter)
    #    nsfw_switch = ctk.CTkSwitch(root, text='NSFW filter', variable=nsfw_value, cursor='hand2', command=lambda: setattr(modules.globals, 'nsfw_filter', nsfw_value.get()))
    #    nsfw_switch.place(relx=0.6, rely=0.7)

    enhancer_value = ctk.BooleanVar(value=modules.globals.fp_ui["face_enhancer"])
    enhancer_switch = ctk.CTkSwitch(
        root,
        text=_("Face Enhancer"),
        variable=enhancer_value,
        cursor="hand2",
        command=lambda: (
            update_tumbler("face_enhancer", enhancer_value.get()),
            save_switch_states(),
        ),
    )
    enhancer_switch.place(relx=0.1, rely=0.45)

    map_faces = ctk.BooleanVar(value=modules.globals.map_faces)
    map_faces_switch = ctk.CTkSwitch(
        root,
        text=_("Map faces"),
        variable=map_faces,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "map_faces", map_faces.get()),
            save_switch_states(),
            close_mapper_window() if not map_faces.get() else None
        ),
    )
    map_faces_switch.place(relx=0.1, rely=0.50)

    poisson_blend_value = ctk.BooleanVar(value=modules.globals.poisson_blend)
    poisson_blend_switch = ctk.CTkSwitch(
        root,
        text=_("Poisson Blend"),
        variable=poisson_blend_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "poisson_blend", poisson_blend_value.get()),
            save_switch_states(),
        ),
    )
    poisson_blend_switch.place(relx=0.1, rely=0.55)

    # --- Model Selection ---

    def destroy_and_reload_model(new_model: str, restart_live: bool = False):
        update_status("Destroying model session...")
        # Stop swapper pool if active
        pool_ref = modules.globals.swapper_pool
        if pool_ref is not None:
            pool_ref.stop()
            modules.globals.swapper_pool = None
        import modules.processors.frame.face_swapper as face_swapper
        face_swapper.clear_face_swapper()

        update_status(f"Loading model {new_model}...")

        # Resolve the camera here, on the main thread: StringVar.get() is a Tcl
        # call and must not run in load_task.
        cam_idx = None
        if restart_live:
            cam_name = CAMERA_VARIABLE.get() if CAMERA_VARIABLE else None
            if CAMERA_NAMES and cam_name and cam_name in CAMERA_NAMES and cam_name != "No cameras found":
                cam_idx = CAMERA_INDICES[CAMERA_NAMES.index(cam_name)]

        def load_task():
            try:
                if face_swapper.pre_check() and face_swapper.pre_start():
                    update_status(f"Model {new_model} loaded successfully.")
                    if cam_idx is not None:
                        call_on_main(lambda: webcam_preview(ROOT, cam_idx))
                else:
                    update_status(f"Failed to load model {new_model}.")
            except Exception as e:
                update_status(f"Error loading model: {e}")

        threading.Thread(target=load_task, daemon=True).start()

    def on_model_change(new_model: str):
        global WEBCAM_STOP_EVENT
        modules.globals.swapper_model = new_model
        save_switch_states()

        if WEBCAM_STOP_EVENT is not None:
            update_status("Stopping live preview...")
            WEBCAM_STOP_EVENT.set()
            ROOT.after(500, lambda: destroy_and_reload_model(new_model, restart_live=True))
        else:
            destroy_and_reload_model(new_model, restart_live=False)

    model_label = ctk.CTkLabel(root, text=_("Model:"))
    model_label.place(relx=0.6, rely=0.55)

    model_variable = ctk.StringVar(value=modules.globals.swapper_model)
    model_optionmenu = ctk.CTkOptionMenu(
        root,
        variable=model_variable,
        values=["inswapper", "hififace", "simswap", "hyperswap", "hyperswap-1b"],
        command=on_model_change,
    )
    model_optionmenu.place(relx=0.74, rely=0.545, relwidth=0.21, relheight=0.04)

    show_fps_value = ctk.BooleanVar(value=modules.globals.show_fps)
    show_fps_switch = ctk.CTkSwitch(
        root,
        text=_("Show FPS"),
        variable=show_fps_value,
        cursor="hand2",
        command=lambda: (
            setattr(modules.globals, "show_fps", show_fps_value.get()),
            save_switch_states(),
        ),
    )
    show_fps_switch.place(relx=0.6, rely=0.50)

    mouth_mask_var = ctk.BooleanVar(value=modules.globals.mouth_mask)
    mouth_mask_switch = ctk.CTkSwitch(
        root,
        text=_("Mouth Mask"),
        variable=mouth_mask_var,
        cursor="hand2",
        command=lambda: setattr(modules.globals, "mouth_mask", mouth_mask_var.get()),
    )
    mouth_mask_switch.place(relx=0.1, rely=0.30)



    start_button = ctk.CTkButton(
        root, text=_("Start"), cursor="hand2", command=lambda: analyze_target(start, root)
    )
    start_button.place(relx=0.15, rely=0.76, relwidth=0.2, relheight=0.05)

    stop_button = ctk.CTkButton(
        root, text=_("Destroy"), cursor="hand2", command=lambda: destroy()
    )
    stop_button.place(relx=0.4, rely=0.76, relwidth=0.2, relheight=0.05)

    preview_button = ctk.CTkButton(
        root, text=_("Preview"), cursor="hand2", command=lambda: toggle_preview()
    )
    preview_button.place(relx=0.65, rely=0.76, relwidth=0.2, relheight=0.05)

    # --- Camera Selection ---
    camera_label = ctk.CTkLabel(root, text=_("Select Camera:"))
    camera_label.place(relx=0.1, rely=0.83, relwidth=0.2, relheight=0.05)

    available_cameras = get_available_cameras()
    camera_indices, camera_names = available_cameras

    global CAMERA_VARIABLE, CAMERA_INDICES, CAMERA_NAMES
    CAMERA_INDICES = camera_indices
    CAMERA_NAMES = camera_names

    if not camera_names or camera_names[0] == "No cameras found":
        camera_variable = ctk.StringVar(value="No cameras found")
        camera_optionmenu = ctk.CTkOptionMenu(
            root,
            variable=camera_variable,
            values=["No cameras found"],
            state="disabled",
        )
    else:
        camera_variable = ctk.StringVar(value=camera_names[0])
        camera_optionmenu = ctk.CTkOptionMenu(
            root, variable=camera_variable, values=camera_names
        )

    camera_optionmenu.place(relx=0.35, rely=0.83, relwidth=0.25, relheight=0.05)

    CAMERA_VARIABLE = camera_variable

    live_button = ctk.CTkButton(
        root,
        text=_("Live"),
        cursor="hand2",
        command=lambda: webcam_preview(
            root,
            (
                camera_indices[camera_names.index(camera_variable.get())]
                if camera_names and camera_names[0] != "No cameras found"
                else None
            ),
        ),
        state=(
            "normal"
            if camera_names and camera_names[0] != "No cameras found"
            else "disabled"
        ),
    )
    live_button.place(relx=0.65, rely=0.83, relwidth=0.2, relheight=0.05)
    # --- End Camera Selection ---

    # 1) Define a DoubleVar for transparency (0 = fully transparent, 1 = fully opaque)
    transparency_var = ctk.DoubleVar(value=1.0)

    def on_transparency_change(value: float):
        # Convert slider value to float
        val = float(value)
        modules.globals.opacity = val  # Set global opacity
        percentage = int(val * 100)

        if percentage == 0:
            modules.globals.fp_ui["face_enhancer"] = False
            update_status("Transparency set to 0% - Face swapping disabled.")
        elif percentage == 100:
            modules.globals.face_swapper_enabled = True
            update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            update_status(f"Transparency set to {percentage}%")

    # 2) Transparency label and slider (placed ABOVE sharpness)
    transparency_label = ctk.CTkLabel(root, text="Transparency:")
    transparency_label.place(relx=0.15, rely=0.60, relwidth=0.2, relheight=0.04)

    transparency_slider = ctk.CTkSlider(
        root,
        from_=0.0,
        to=1.0,
        variable=transparency_var,
        command=on_transparency_change,
        fg_color="#E0E0E0",
        progress_color="#007BFF",
        button_color="#FFFFFF",
        button_hover_color="#CCCCCC",
        height=5,
        border_width=1,
        corner_radius=3,
    )
    transparency_slider.place(relx=0.35, rely=0.62, relwidth=0.5, relheight=0.02)

    # 3) Sharpness label & slider
    sharpness_var = ctk.DoubleVar(value=0.15)  # start at 0.15
    def on_sharpness_change(value: float):
        modules.globals.sharpness = float(value)
        update_status(f"Sharpness set to {value:.1f}")

    sharpness_label = ctk.CTkLabel(root, text="Sharpness:")
    sharpness_label.place(relx=0.15, rely=0.65, relwidth=0.2, relheight=0.04)

    sharpness_slider = ctk.CTkSlider(
        root,
        from_=0.0,
        to=5.0,
        variable=sharpness_var,
        command=on_sharpness_change,
        fg_color="#E0E0E0",
        progress_color="#007BFF",
        button_color="#FFFFFF",
        button_hover_color="#CCCCCC",
        height=5,
        border_width=1,
        corner_radius=3,
    )
    sharpness_slider.place(relx=0.35, rely=0.67, relwidth=0.5, relheight=0.02)

    # 4) Chin Blend weight label & slider
    chin_blend_var = ctk.DoubleVar(value=0.5) # start at 0.5
    def on_chin_blend_change(value: float):
        modules.globals.chin_blend_weight = float(value)
        update_status(f"Chin blend strength set to {value * 100:.0f}%")
        
    chin_blend_label = ctk.CTkLabel(root, text="Chin Blend:")
    chin_blend_label.place(relx=0.15, rely=0.70, relwidth=0.2, relheight=0.04)
    
    chin_blend_slider = ctk.CTkSlider(
        root,
        from_=0.0,
        to=1.0,
        variable=chin_blend_var,
        command=on_chin_blend_change,
        fg_color="#E0E0E0",
        progress_color="#007BFF",
        button_color="#FFFFFF",
        button_hover_color="#CCCCCC",
        height=5,
        border_width=1,
        corner_radius=3,
    )
    chin_blend_slider.place(relx=0.35, rely=0.72, relwidth=0.5, relheight=0.02)

    # Status and link at the bottom
    global status_label
    status_label = ctk.CTkLabel(root, text=None, justify="center")
    status_label.place(relx=0.1, rely=0.90, relwidth=0.8)

    donate_label = ctk.CTkLabel(
        root, text="Deep Live Cam", justify="center", cursor="hand2"
    )
    donate_label.place(relx=0.1, rely=0.94, relwidth=0.8)
    donate_label.configure(
        text_color=ctk.ThemeManager.theme.get("URL").get("text_color")
    )
    donate_label.bind(
        "<Button>", lambda event: webbrowser.open("https://deeplivecam.net")
    )

    return root


def close_mapper_window():
    global POPUP, POPUP_LIVE
    if POPUP and POPUP.winfo_exists():
        POPUP.destroy()
        POPUP = None
    if POPUP_LIVE and POPUP_LIVE.winfo_exists():
        POPUP_LIVE.destroy()
        POPUP_LIVE = None


def analyze_target(start: Callable[[], None], root: ctk.CTk):
    if POPUP is not None and POPUP.winfo_exists():
        update_status("Please complete pop-up or close it.")
        return

    if modules.globals.map_faces:
        modules.globals.source_target_map = []

        if is_image(modules.globals.target_path):
            update_status("Getting unique faces")
            get_unique_faces_from_target_image()
        elif is_video(modules.globals.target_path):
            update_status("Getting unique faces")
            get_unique_faces_from_target_video()

        if len(modules.globals.source_target_map) > 0:
            create_source_target_popup(start, root, modules.globals.source_target_map)
        else:
            update_status("No faces found in target")
    else:
        select_output_path(start)


def create_source_target_popup(
        start: Callable[[], None], root: ctk.CTk, map: list
) -> None:
    global POPUP, popup_status_label

    POPUP = ctk.CTkToplevel(root)
    POPUP.title(_("Source x Target Mapper"))
    POPUP.geometry(f"{POPUP_WIDTH}x{POPUP_HEIGHT}")
    POPUP.focus()

    def on_submit_click(start):
        if has_valid_map():
            POPUP.destroy()
            select_output_path(start)
        else:
            update_pop_status("Atleast 1 source with target is required!")

    scrollable_frame = ctk.CTkScrollableFrame(
        POPUP, width=POPUP_SCROLL_WIDTH, height=POPUP_SCROLL_HEIGHT
    )
    scrollable_frame.grid(row=0, column=0, padx=0, pady=0, sticky="nsew")

    def on_button_click(map, button_num):
        map = update_popup_source(scrollable_frame, map, button_num)

    for item in map:
        id = item["id"]

        button = ctk.CTkButton(
            scrollable_frame,
            text=_("Select source image"),
            command=lambda id=id: on_button_click(map, id),
            width=DEFAULT_BUTTON_WIDTH,
            height=DEFAULT_BUTTON_HEIGHT,
        )
        button.grid(row=id, column=0, padx=50, pady=10)

        x_label = ctk.CTkLabel(
            scrollable_frame,
            text="X",
            width=MAPPER_PREVIEW_MAX_WIDTH,
            height=MAPPER_PREVIEW_MAX_HEIGHT,
        )
        x_label.grid(row=id, column=2, padx=10, pady=10)

        image = Image.fromarray(gpu_cvt_color(item["target"]["cv2"], cv2.COLOR_BGR2RGB))
        image = image.resize(
            (MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT), Image.LANCZOS
        )
        tk_image = ctk.CTkImage(image, size=image.size)

        target_image = ctk.CTkLabel(
            scrollable_frame,
            text=f"T-{id}",
            width=MAPPER_PREVIEW_MAX_WIDTH,
            height=MAPPER_PREVIEW_MAX_HEIGHT,
        )
        target_image.grid(row=id, column=3, padx=10, pady=10)
        target_image.configure(image=tk_image)

    popup_status_label = ctk.CTkLabel(POPUP, text=None, justify="center")
    popup_status_label.grid(row=1, column=0, pady=15)

    close_button = ctk.CTkButton(
        POPUP, text=_("Submit"), command=lambda: on_submit_click(start)
    )
    close_button.grid(row=2, column=0, pady=10)


def update_popup_source(
        scrollable_frame: ctk.CTkScrollableFrame, map: list, button_num: int
) -> list:
    global source_label_dict

    source_path = ctk.filedialog.askopenfilename(
        title=_("select an source image"),
        initialdir=RECENT_DIRECTORY_SOURCE,
        filetypes=[img_ft],
    )

    if "source" in map[button_num]:
        map[button_num].pop("source")
        source_label_dict[button_num].destroy()
        del source_label_dict[button_num]

    if source_path == "":
        return map
    else:
        cv2_img = cv2.imread(source_path)
        face = get_one_face(cv2_img)

        if face:
            x_min, y_min, x_max, y_max = face["bbox"]

            map[button_num]["source"] = {
                "cv2": cv2_img[int(y_min): int(y_max), int(x_min): int(x_max)],
                "face": face,
            }

            image = Image.fromarray(
                gpu_cvt_color(map[button_num]["source"]["cv2"], cv2.COLOR_BGR2RGB)
            )
            image = image.resize(
                (MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT), Image.LANCZOS
            )
            tk_image = ctk.CTkImage(image, size=image.size)

            source_image = ctk.CTkLabel(
                scrollable_frame,
                text=f"S-{button_num}",
                width=MAPPER_PREVIEW_MAX_WIDTH,
                height=MAPPER_PREVIEW_MAX_HEIGHT,
            )
            source_image.grid(row=button_num, column=1, padx=10, pady=10)
            source_image.configure(image=tk_image)
            source_label_dict[button_num] = source_image
        else:
            update_pop_status("Face could not be detected in last upload!")
        return map


def create_preview(parent: ctk.CTkToplevel) -> ctk.CTkToplevel:
    global preview_label, preview_slider

    preview = ctk.CTkToplevel(parent)
    preview.withdraw()
    preview.title(_("Preview"))
    preview.configure()
    preview.protocol("WM_DELETE_WINDOW", lambda: toggle_preview())
    preview.resizable(width=True, height=True)

    preview_label = ctk.CTkLabel(preview, text=None)
    preview_label.pack(fill="both", expand=True)

    preview_slider = ctk.CTkSlider(
        preview, from_=0, to=0, command=lambda frame_value: update_preview(frame_value)
    )

    return preview


def update_status(text: str) -> None:
    # Tk only from the main thread: a worker calling configure()/update() while
    # holding the face swapper lock deadlocked the UI on model switch. Even
    # ROOT.after() is a Tcl call, so workers only enqueue.
    if threading.current_thread() is not threading.main_thread():
        call_on_main(lambda: status_label.configure(text=_(text)))
        return
    status_label.configure(text=_(text))
    ROOT.update()


_MAIN_CALLS: "queue.SimpleQueue[Callable[[], None]]" = queue.SimpleQueue()


def call_on_main(fn: Callable[[], None]) -> None:
    """Run fn on the Tk main thread. Safe from any thread (no Tcl call here)."""
    _MAIN_CALLS.put(fn)


def _drain_status_queue() -> None:
    """Main-thread poller (100 ms) for work posted by worker threads.

    Reschedules first and runs each call as its own Tk event, so a call that
    blocks (webcam_preview runs a ROOT.update() loop) does not stop the poller."""
    ROOT.after(100, _drain_status_queue)
    while not _MAIN_CALLS.empty():
        ROOT.after(0, _MAIN_CALLS.get_nowait())


def update_pop_status(text: str) -> None:
    popup_status_label.configure(text=_(text))


def update_pop_live_status(text: str) -> None:
    popup_status_label_live.configure(text=_(text))


def update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    # If we're currently in a live preview, update the frame processors
    if PREVIEW.state() == "normal":
        global frame_processors
        frame_processors = get_frame_processors_modules(
            modules.globals.frame_processors
        )


def select_source_path() -> None:
    global RECENT_DIRECTORY_SOURCE, img_ft, vid_ft

    PREVIEW.withdraw()
    source_path = ctk.filedialog.askopenfilename(
        title=_("select an source image"),
        initialdir=RECENT_DIRECTORY_SOURCE,
        filetypes=[img_ft],
    )
    if is_image(source_path):
        modules.globals.source_path = source_path
        RECENT_DIRECTORY_SOURCE = os.path.dirname(modules.globals.source_path)
        image = render_image_preview(modules.globals.source_path, (200, 200))
        source_label.configure(image=image)
    else:
        modules.globals.source_path = None
        source_label.configure(image=None)


def swap_faces_paths() -> None:
    global RECENT_DIRECTORY_SOURCE, RECENT_DIRECTORY_TARGET

    source_path = modules.globals.source_path
    target_path = modules.globals.target_path

    if not is_image(source_path) or not is_image(target_path):
        return

    modules.globals.source_path = target_path
    modules.globals.target_path = source_path

    RECENT_DIRECTORY_SOURCE = os.path.dirname(modules.globals.source_path)
    RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)

    PREVIEW.withdraw()

    source_image = render_image_preview(modules.globals.source_path, (200, 200))
    source_label.configure(image=source_image)

    target_image = render_image_preview(modules.globals.target_path, (200, 200))
    target_label.configure(image=target_image)


def select_target_path() -> None:
    global RECENT_DIRECTORY_TARGET, img_ft, vid_ft

    PREVIEW.withdraw()
    target_path = ctk.filedialog.askopenfilename(
        title=_("select an target image or video"),
        initialdir=RECENT_DIRECTORY_TARGET,
        filetypes=[img_ft, vid_ft],
    )
    if is_image(target_path):
        modules.globals.target_path = target_path
        RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)
        image = render_image_preview(modules.globals.target_path, (200, 200))
        target_label.configure(image=image)
    elif is_video(target_path):
        modules.globals.target_path = target_path
        RECENT_DIRECTORY_TARGET = os.path.dirname(modules.globals.target_path)
        video_frame = render_video_preview(target_path, (200, 200))
        target_label.configure(image=video_frame)
    else:
        modules.globals.target_path = None
        target_label.configure(image=None)


def select_output_path(start: Callable[[], None]) -> None:
    global RECENT_DIRECTORY_OUTPUT, img_ft, vid_ft

    if is_image(modules.globals.target_path):
        output_path = ctk.filedialog.asksaveasfilename(
            title=_("save image output file"),
            filetypes=[img_ft],
            defaultextension=".png",
            initialfile="output.png",
            initialdir=RECENT_DIRECTORY_OUTPUT,
        )
    elif is_video(modules.globals.target_path):
        output_path = ctk.filedialog.asksaveasfilename(
            title=_("save video output file"),
            filetypes=[vid_ft],
            defaultextension=".mp4",
            initialfile="output.mp4",
            initialdir=RECENT_DIRECTORY_OUTPUT,
        )
    else:
        output_path = None
    if output_path:
        modules.globals.output_path = output_path
        RECENT_DIRECTORY_OUTPUT = os.path.dirname(modules.globals.output_path)
        start()


def check_and_ignore_nsfw(target, destroy: Callable = None) -> bool:
    """Check if the target is NSFW.
    TODO: Consider to make blur the target.
    """
    from numpy import ndarray
    from modules.predicter import predict_image, predict_video, predict_frame

    if type(target) is str:  # image/video file path
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif type(target) is ndarray:  # frame object
        check_nsfw = predict_frame
    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(
                to_quit=False
            )  # Do not need to destroy the window frame if the target is NSFW
        update_status("Processing ignored!")
        return True
    else:
        return False


def fit_image_to_size(image, width: int, height: int):
    if width is None and height is None:
        return image
    h, w, _ = image.shape
    ratio_h = 0.0
    ratio_w = 0.0
    if width > height:
        ratio_h = height / h
    else:
        ratio_w = width / w
    ratio = max(ratio_w, ratio_h)
    new_size = (int(ratio * w), int(ratio * h))
    return gpu_resize(image, dsize=new_size)


def render_image_preview(image_path: str, size: Tuple[int, int]) -> ctk.CTkImage:
    image = Image.open(image_path)
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return ctk.CTkImage(image, size=image.size)


def render_video_preview(
        video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> ctk.CTkImage:
    capture = cv2.VideoCapture(video_path)
    if frame_number:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    has_frame, frame = capture.read()
    if has_frame:
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.fit(image, size, Image.LANCZOS)
        return ctk.CTkImage(image, size=image.size)
    capture.release()
    cv2.destroyAllWindows()


def toggle_preview() -> None:
    if PREVIEW.state() == "normal":
        PREVIEW.withdraw()
    elif modules.globals.source_path and modules.globals.target_path:
        init_preview()
        update_preview()


def init_preview() -> None:
    if is_image(modules.globals.target_path):
        preview_slider.pack_forget()
    if is_video(modules.globals.target_path):
        video_frame_total = get_video_frame_total(modules.globals.target_path)
        preview_slider.configure(to=video_frame_total)
        preview_slider.pack(fill="x")
        preview_slider.set(0)


def update_preview(frame_number: int = 0) -> None:
    if modules.globals.source_path and modules.globals.target_path:
        update_status("Processing...")
        temp_frame = get_video_frame(modules.globals.target_path, frame_number)
        if temp_frame is None:
            update_status("Cannot read the target.")
            return
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_img = cv2.imread(modules.globals.source_path)
        if source_img is None:
            update_status("Cannot read the source image.")
            return
        source_face = get_one_face(source_img)
        for frame_processor in get_frame_processors_modules(
                modules.globals.frame_processors
        ):
            temp_frame = frame_processor.process_frame(source_face, temp_frame)
        image = Image.fromarray(gpu_cvt_color(temp_frame, cv2.COLOR_BGR2RGB))
        image = ImageOps.contain(
            image, (PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT), Image.LANCZOS
        )
        image = ctk.CTkImage(image, size=image.size)
        preview_label.configure(image=image)
        update_status("Processing succeed!")
        PREVIEW.deiconify()


def webcam_preview(root: ctk.CTk, camera_index: int):
    global POPUP_LIVE

    if POPUP_LIVE and POPUP_LIVE.winfo_exists():
        update_status("Source x Target Mapper is already open.")
        POPUP_LIVE.focus()
        return

    if not modules.globals.map_faces:
        if modules.globals.source_path is None:
            update_status("Please select a source image first")
            return
        create_webcam_preview(camera_index)
    else:
        modules.globals.source_target_map = []
        create_source_target_popup_for_webcam(
            root, modules.globals.source_target_map, camera_index
        )



def get_available_cameras():
    """Returns a list of available camera names and indices."""
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()

            # Create list of indices and names
            camera_indices = list(range(len(devices)))
            camera_names = devices

            # If no cameras found through DirectShow, try OpenCV fallback
            if not camera_names:
                # Try to open camera with index -1 and 0
                test_indices = [-1, 0]
                working_cameras = []

                for idx in test_indices:
                    cap = cv2.VideoCapture(idx)
                    if cap.isOpened():
                        working_cameras.append(f"Camera {idx}")
                        cap.release()

                if working_cameras:
                    return test_indices[: len(working_cameras)], working_cameras

            # If still no cameras found, return empty lists
            if not camera_names:
                return [], ["No cameras found"]

            return camera_indices, camera_names

        except Exception as e:
            print(f"Error detecting cameras: {str(e)}")
            return [], ["No cameras found"]
    else:
        # Unix-like systems (Linux/Mac) camera detection
        camera_indices = []
        camera_names = []

        if platform.system() == "Darwin":  # macOS specific handling
            # AVFoundation only: CAP_ANY falls through to the OBSENSOR (Orbbec
            # SDK) backend on a failed index and floods the console. AVFoundation
            # indices are contiguous, so stop at the first one that fails.
            for i in range(4):
                cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
                opened = cap.isOpened()
                cap.release()
                if not opened:
                    break
                camera_indices.append(i)
                camera_names.append("FaceTime Camera" if i == 0 else f"Camera {i}")
        else:
            # Linux camera detection - test first 10 indices
            for i in range(10):
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    camera_indices.append(i)
                    camera_names.append(f"Camera {i}")
                    cap.release()

        if not camera_names:
            return [], ["No cameras found"]

        return camera_indices, camera_names


def _capture_thread_func(cap, capture_queue, stop_event):
    """Capture thread: reads frames from camera and puts them into the queue.
    Drops frames when the queue is full to avoid backpressure on the camera."""
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            stop_event.set()
            break
        try:
            capture_queue.put_nowait(frame)
        except queue.Full:
            # Drop the oldest frame and enqueue the new one
            try:
                capture_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                capture_queue.put_nowait(frame)
            except queue.Full:
                pass


# How often to run full face detection. On intermediate frames the last
# detected face positions are reused, which significantly reduces the
# per-frame cost of the processing thread.
DETECT_EVERY_N = 8


def _processing_thread_func(capture_queue, processed_queue, stop_event):
    """Processing thread: takes raw frames from capture_queue, applies face
    processing, and puts results into processed_queue. Drops processed frames
    when the output queue is full so the UI always gets the latest result.

    Uses DETECT_EVERY_N to skip expensive face detection on intermediate
    frames, reusing cached face positions instead.

    When hyperswap is active (no map_faces, no many_faces) the swapper runs
    through SwapperPool (submit/collect pipeline) so that inference overlaps
    with detection/post-processing of the next frame — the main FPS gain
    expected from the dual-session pipeline (Faza 1, TODO.md).
    """
    frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
    # Find the face_swapper module for apply_post_processing.
    fs_mod = next((fp for fp in frame_processors
                   if fp.NAME == "DLC.FACE-SWAPPER"), None)
    # Find face_enhancer module for drain-time enhancement.
    enh_mod = next((fp for fp in frame_processors
                    if fp.NAME == "DLC.FACE-ENHANCER"), None)
    source_image = None
    source_image_path = None
    prev_time = time.time()
    fps_update_interval = 0.5
    frame_count = 0
    fps = 0
    tracker = FaceTracker()
    proc_frame_index = 0
    cached_target_face = None  # cached single-face result
    cached_many_faces = None   # cached many-faces result
    pool = None

    def _use_pool() -> bool:
        """Pool for the hyperswap single-face fast path, ON BY DEFAULT (Faza 3.2).

        After moving all per-frame CPU work off the worker (GIL relief), the
        single-session pool (GPU) overlaps inference with detection and
        finalization; PacedEmitter evens out the frame cadence. --dual-session
        adds a second session on the ANE (opt-in, TODO.md 2.3). poisson_blend is
        excluded because the pool path carries no pre-swap full frame for it."""
        m = modules.globals.swapper_model
        # The pool builds CoreML sessions; on CUDA/CPU the serial path keeps
        # the user's execution providers.
        return ("CoreMLExecutionProvider" in modules.globals.execution_providers
                and m.startswith("hyperswap")
                and not modules.globals.map_faces
                and not modules.globals.many_faces
                and not modules.globals.poisson_blend)

    def _ensure_pool():
        nonlocal pool
        if pool is not None:
            return
        from modules.swapper_pool import SwapperPool
        from modules.processors.frame.face_swapper import get_model_name, models_dir
        model_path = os.path.join(models_dir, get_model_name())
        pool = SwapperPool(
            model_path,
            use_gpu_session=modules.globals.dual_session,
            max_in_flight=3,
        )
        pool.start()
        modules.globals.swapper_pool = pool

    def _push_processed(frame):
        """Put frame into processed_queue with drop-oldest semantics."""
        nonlocal frame_count, fps, prev_time
        current_time = time.time()
        frame_count += 1
        if current_time - prev_time >= fps_update_interval:
            fps = frame_count / (current_time - prev_time)
            frame_count = 0
            prev_time = current_time

        if modules.globals.show_fps:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
        try:
            processed_queue.put_nowait(frame)
        except queue.Full:
            try:
                processed_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                processed_queue.put_nowait(frame)
            except queue.Full:
                pass

    # Pool results are emitted on a steady cadence by their own thread
    # (modules/pacing.py), so detect frames do not show up as stutter.
    from modules.pacing import PacedEmitter
    pacer = PacedEmitter(_push_processed)

    while not stop_event.is_set():
        # --- 1. DRAIN — collect finished pool jobs (MAIN-thread finalization) ---
        if pool is not None:
            for res in pool.collect_ready():
                out_frame = res.frame
                # Finalize: denorm + paste-back + mouth mask + opacity (the CPU
                # work the worker no longer does — Faza 3.2 GIL relief).
                if not res.passthrough and res.pred_img is not None and fs_mod is not None:
                    out_frame = fs_mod.finalize_swap(
                        res.swapper, res.target_face, out_frame,
                        res.pred_img, res.pred_mask, res.aimg, res.M)
                # Run enhancer after swap, on the collected frame
                face = res.target_face
                if (face is not None and enh_mod is not None
                        and modules.globals.fp_ui.get("face_enhancer", False)):
                    out_frame = enh_mod.process_frame(None, out_frame, detected_faces=[face])
                # Post-processing (sharpening, interpolation)
                if fs_mod is not None:
                    bboxes = [res.bbox] if res.bbox is not None else []
                    out_frame = fs_mod.apply_post_processing(out_frame, bboxes)
                pacer.push(out_frame)

        # --- 2. CAPTURE ---
        try:
            frame = capture_queue.get(timeout=0.05)
        except queue.Empty:
            continue

        temp_frame = frame.copy()
        proc_frame_index += 1
        run_detection = (proc_frame_index % DETECT_EVERY_N == 1) or \
            (cached_target_face is None and cached_many_faces is None)

        if modules.globals.live_mirror:
            temp_frame = gpu_flip(temp_frame, 1)

        # --- 3. DETECTION / TRACKING (shared, always sequential) ---
        have_targets = False
        if not modules.globals.map_faces:
            # Re-read when the user picks another source during Live (upstream fix);
            # an unreadable file gives no source face instead of an exception.
            if modules.globals.source_path != source_image_path:
                source_image_path = modules.globals.source_path
                img = cv2.imread(source_image_path) if source_image_path else None
                source_image = get_one_face(img) if img is not None else None

            if run_detection:
                if modules.globals.many_faces:
                    raw_faces = get_many_faces(temp_frame) or []
                    cached_many_faces = tracker.update(temp_frame, raw_faces)
                    cached_target_face = None
                else:
                    raw_face = detect_one_face_fast(temp_frame)
                    raw_faces = [raw_face] if raw_face is not None else []
                    if modules.globals.mouth_mask and raw_faces:
                        ensure_landmarks(temp_frame, raw_faces)
                    tracked_faces = tracker.update(temp_frame, raw_faces)
                    cached_target_face = tracked_faces[0] if tracked_faces else None
                    cached_many_faces = None
            else:
                if modules.globals.many_faces:
                    cached_many_faces = tracker.update(temp_frame)
                    cached_target_face = None
                else:
                    tracked_faces = tracker.update(temp_frame)
                    cached_target_face = tracked_faces[0] if tracked_faces else None
                    cached_many_faces = None

            if cached_target_face is not None or cached_many_faces:
                have_targets = True

        # --- 4. SWAP (pool vs legacy) ---
        use_pool = _use_pool()
        if use_pool:
            _ensure_pool()
            if (have_targets and not modules.globals.many_faces
                    and cached_target_face is not None and source_image is not None):
                # prepare (align + latent) runs on THIS thread; the worker runs
                # infer() only. If the pool is full the frame is silently dropped
                # (the caller drains on the next loop iteration).
                ref = pool.reference_swapper
                blob, latent, aimg, M = ref.prepare(temp_frame, cached_target_face, source_image)
                pool.try_submit(temp_frame, cached_target_face, blob, latent, aimg, M)
            else:
                # No face or many_faces — passthrough to maintain ordering
                pool.submit_passthrough(temp_frame, bbox=None, face=cached_target_face)
        else:
            # --- Legacy path (no pool) ---
            if modules.globals.map_faces:
                modules.globals.target_path = None
                for frame_processor in frame_processors:
                    if frame_processor.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui.get("face_enhancer", False):
                            detected_faces = (
                                cached_many_faces if modules.globals.many_faces
                                else ([cached_target_face] if cached_target_face is not None else [])
                            )
                            temp_frame = frame_processor.process_frame_v2(temp_frame, detected_faces=detected_faces)
                    else:
                        temp_frame = frame_processor.process_frame_v2(temp_frame)
            else:
                for frame_processor in frame_processors:
                    if frame_processor.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui.get("face_enhancer", False):
                            detected_faces = (
                                cached_many_faces if modules.globals.many_faces
                                else ([cached_target_face] if cached_target_face is not None else [])
                            )
                            temp_frame = frame_processor.process_frame(None, temp_frame, detected_faces=detected_faces)
                    elif frame_processor.NAME == "DLC.FACE-SWAPPER":
                        swapped_bboxes = []
                        if modules.globals.many_faces and cached_many_faces:
                            for t_face in cached_many_faces:
                                temp_frame = frame_processor.swap_face(source_image, t_face, temp_frame)
                                if hasattr(t_face, 'bbox') and t_face.bbox is not None:
                                    swapped_bboxes.append(t_face.bbox.astype(int))
                        elif cached_target_face is not None:
                            temp_frame = frame_processor.swap_face(source_image, cached_target_face, temp_frame)
                            if hasattr(cached_target_face, 'bbox') and cached_target_face.bbox is not None:
                                swapped_bboxes.append(cached_target_face.bbox.astype(int))
                        temp_frame = frame_processor.apply_post_processing(temp_frame, swapped_bboxes)
                    else:
                        temp_frame = frame_processor.process_frame(source_image, temp_frame)

            # Once a pool exists, its frames may still be held in the pacer:
            # emit through it too, so output stays ordered and single-threaded.
            if pool is not None:
                pacer.push(temp_frame)
            else:
                _push_processed(temp_frame)

    pacer.close(flush=False)
    # Stop our own pool too: Live may have been stopped while _ensure_pool was
    # still compiling, after create_webcam_preview stopped waiting for us.
    if pool is not None:
        pool.stop()
        if modules.globals.swapper_pool is pool:
            modules.globals.swapper_pool = None


def create_webcam_preview(camera_index: int):
    global preview_label, PREVIEW, WEBCAM_STOP_EVENT

    cap = VideoCapturer(camera_index)
    if not cap.start(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT, 60):
        update_status("Failed to start camera")
        return

    preview_label.configure(width=PREVIEW_DEFAULT_WIDTH, height=PREVIEW_DEFAULT_HEIGHT)
    PREVIEW.deiconify()

    # Queues for decoupling capture from processing and processing from display.
    # Small maxsize ensures we always work on recent frames and drop stale ones.
    capture_queue = queue.Queue(maxsize=2)
    processed_queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()
    WEBCAM_STOP_EVENT = stop_event

    # Start capture thread
    cap_thread = threading.Thread(
        target=_capture_thread_func,
        args=(cap, capture_queue, stop_event),
        daemon=True,
    )
    cap_thread.start()

    # Start processing thread
    proc_thread = threading.Thread(
        target=_processing_thread_func,
        args=(capture_queue, processed_queue, stop_event),
        daemon=True,
    )
    proc_thread.start()

    streamer = None

    # Main (UI) thread: pull processed frames and update the display
    while not stop_event.is_set():
        try:
            temp_frame = processed_queue.get(timeout=0.03)
        except queue.Empty:
            ROOT.update()
            continue

        if modules.globals.stream_udp:
            if streamer is None:
                from modules.streamer import UDPStreamer
                height, width = temp_frame.shape[:2]
                streamer = UDPStreamer(modules.globals.stream_udp, width, height, fps=30.0)
                streamer.start()
            streamer.write(temp_frame)

        # Downscale to the preview window size. Both live_resizable branches
        # were identical, so this is a single unconditional call. Behavior for
        # the uninitialized window (winfo_width/height == 1) is unchanged: the
        # call args match the previous code exactly, so fit_image_to_size
        # handles that boundary case the same way it did before.
        temp_frame = fit_image_to_size(
            temp_frame, PREVIEW.winfo_width(), PREVIEW.winfo_height()
        )

        # Color-convert AFTER downscaling so BGR2RGB runs on the smaller buffer.
        # fit_image_to_size already produced the target size, so the previous
        # ImageOps.contain() pass resized the image to a size it already had --
        # a redundant full-frame LANCZOS resample -- and has been removed.
        image = gpu_cvt_color(temp_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image = ctk.CTkImage(image, size=image.size)
        preview_label.configure(image=image)
        ROOT.update()

        if PREVIEW.state() == "withdrawn":
            break

    # Signal threads to stop and wait for them
    stop_event.set()
    WEBCAM_STOP_EVENT = None
    cap_thread.join(timeout=2.0)
    proc_thread.join(timeout=2.0)
    # Stop the swapper pool if active
    pool_ref = modules.globals.swapper_pool
    if pool_ref is not None:
        pool_ref.stop()
        modules.globals.swapper_pool = None
    cap.release()
    if streamer is not None:
        streamer.stop()
    PREVIEW.withdraw()


def create_source_target_popup_for_webcam(
        root: ctk.CTk, map: list, camera_index: int
) -> None:
    global POPUP_LIVE, popup_status_label_live

    POPUP_LIVE = ctk.CTkToplevel(root)
    POPUP_LIVE.title(_("Source x Target Mapper"))
    POPUP_LIVE.geometry(f"{POPUP_LIVE_WIDTH}x{POPUP_LIVE_HEIGHT}")
    POPUP_LIVE.focus()

    def on_submit_click():
        if has_valid_map():
            simplify_maps()
            update_pop_live_status("Mappings successfully submitted!")
            create_webcam_preview(camera_index)  # Open the preview window
        else:
            update_pop_live_status("At least 1 source with target is required!")

    def on_add_click():
        add_blank_map()
        refresh_data(map)
        update_pop_live_status("Please provide mapping!")

    def on_clear_click():
        clear_source_target_images(map)
        refresh_data(map)
        update_pop_live_status("All mappings cleared!")

    popup_status_label_live = ctk.CTkLabel(POPUP_LIVE, text=None, justify="center")
    popup_status_label_live.grid(row=1, column=0, pady=15)

    add_button = ctk.CTkButton(POPUP_LIVE, text=_("Add"), command=lambda: on_add_click())
    add_button.place(relx=0.1, rely=0.92, relwidth=0.2, relheight=0.05)

    clear_button = ctk.CTkButton(POPUP_LIVE, text=_("Clear"), command=lambda: on_clear_click())
    clear_button.place(relx=0.4, rely=0.92, relwidth=0.2, relheight=0.05)

    close_button = ctk.CTkButton(
        POPUP_LIVE, text=_("Submit"), command=lambda: on_submit_click()
    )
    close_button.place(relx=0.7, rely=0.92, relwidth=0.2, relheight=0.05)



def clear_source_target_images(map: list):
    global source_label_dict_live, target_label_dict_live

    for item in map:
        if "source" in item:
            del item["source"]
        if "target" in item:
            del item["target"]

    for button_num in list(source_label_dict_live.keys()):
        source_label_dict_live[button_num].destroy()
        del source_label_dict_live[button_num]

    for button_num in list(target_label_dict_live.keys()):
        target_label_dict_live[button_num].destroy()
        del target_label_dict_live[button_num]


def refresh_data(map: list):
    global POPUP_LIVE

    scrollable_frame = ctk.CTkScrollableFrame(
        POPUP_LIVE, width=POPUP_LIVE_SCROLL_WIDTH, height=POPUP_LIVE_SCROLL_HEIGHT
    )
    scrollable_frame.grid(row=0, column=0, padx=0, pady=0, sticky="nsew")

    def on_sbutton_click(map, button_num):
        map = update_webcam_source(scrollable_frame, map, button_num)

    def on_tbutton_click(map, button_num):
        map = update_webcam_target(scrollable_frame, map, button_num)

    for item in map:
        id = item["id"]

        button = ctk.CTkButton(
            scrollable_frame,
            text=_("Select source image"),
            command=lambda id=id: on_sbutton_click(map, id),
            width=DEFAULT_BUTTON_WIDTH,
            height=DEFAULT_BUTTON_HEIGHT,
        )
        button.grid(row=id, column=0, padx=30, pady=10)

        x_label = ctk.CTkLabel(
            scrollable_frame,
            text="X",
            width=MAPPER_PREVIEW_MAX_WIDTH,
            height=MAPPER_PREVIEW_MAX_HEIGHT,
        )
        x_label.grid(row=id, column=2, padx=10, pady=10)

        button = ctk.CTkButton(
            scrollable_frame,
            text=_("Select target image"),
            command=lambda id=id: on_tbutton_click(map, id),
            width=DEFAULT_BUTTON_WIDTH,
            height=DEFAULT_BUTTON_HEIGHT,
        )
        button.grid(row=id, column=3, padx=20, pady=10)

        if "source" in item:
            image = Image.fromarray(
                gpu_cvt_color(item["source"]["cv2"], cv2.COLOR_BGR2RGB)
            )
            image = image.resize(
                (MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT), Image.LANCZOS
            )
            tk_image = ctk.CTkImage(image, size=image.size)

            source_image = ctk.CTkLabel(
                scrollable_frame,
                text=f"S-{id}",
                width=MAPPER_PREVIEW_MAX_WIDTH,
                height=MAPPER_PREVIEW_MAX_HEIGHT,
            )
            source_image.grid(row=id, column=1, padx=10, pady=10)
            source_image.configure(image=tk_image)

        if "target" in item:
            image = Image.fromarray(
                gpu_cvt_color(item["target"]["cv2"], cv2.COLOR_BGR2RGB)
            )
            image = image.resize(
                (MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT), Image.LANCZOS
            )
            tk_image = ctk.CTkImage(image, size=image.size)

            target_image = ctk.CTkLabel(
                scrollable_frame,
                text=f"T-{id}",
                width=MAPPER_PREVIEW_MAX_WIDTH,
                height=MAPPER_PREVIEW_MAX_HEIGHT,
            )
            target_image.grid(row=id, column=4, padx=20, pady=10)
            target_image.configure(image=tk_image)


def update_webcam_source(
        scrollable_frame: ctk.CTkScrollableFrame, map: list, button_num: int
) -> list:
    global source_label_dict_live

    source_path = ctk.filedialog.askopenfilename(
        title=_("select an source image"),
        initialdir=RECENT_DIRECTORY_SOURCE,
        filetypes=[img_ft],
    )

    if "source" in map[button_num]:
        map[button_num].pop("source")
        source_label_dict_live[button_num].destroy()
        del source_label_dict_live[button_num]

    if source_path == "":
        return map
    else:
        cv2_img = cv2.imread(source_path)
        face = get_one_face(cv2_img)

        if face:
            x_min, y_min, x_max, y_max = face["bbox"]

            map[button_num]["source"] = {
                "cv2": cv2_img[int(y_min): int(y_max), int(x_min): int(x_max)],
                "face": face,
            }

            image = Image.fromarray(
                gpu_cvt_color(map[button_num]["source"]["cv2"], cv2.COLOR_BGR2RGB)
            )
            image = image.resize(
                (MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT), Image.LANCZOS
            )
            tk_image = ctk.CTkImage(image, size=image.size)

            source_image = ctk.CTkLabel(
                scrollable_frame,
                text=f"S-{button_num}",
                width=MAPPER_PREVIEW_MAX_WIDTH,
                height=MAPPER_PREVIEW_MAX_HEIGHT,
            )
            source_image.grid(row=button_num, column=1, padx=10, pady=10)
            source_image.configure(image=tk_image)
            source_label_dict_live[button_num] = source_image
        else:
            update_pop_live_status("Face could not be detected in last upload!")
        return map


def update_webcam_target(
        scrollable_frame: ctk.CTkScrollableFrame, map: list, button_num: int
) -> list:
    global target_label_dict_live

    target_path = ctk.filedialog.askopenfilename(
        title=_("select an target image"),
        initialdir=RECENT_DIRECTORY_SOURCE,
        filetypes=[img_ft],
    )

    if "target" in map[button_num]:
        map[button_num].pop("target")
        target_label_dict_live[button_num].destroy()
        del target_label_dict_live[button_num]

    if target_path == "":
        return map
    else:
        cv2_img = cv2.imread(target_path)
        face = get_one_face(cv2_img)

        if face:
            x_min, y_min, x_max, y_max = face["bbox"]

            map[button_num]["target"] = {
                "cv2": cv2_img[int(y_min): int(y_max), int(x_min): int(x_max)],
                "face": face,
            }

            image = Image.fromarray(
                gpu_cvt_color(map[button_num]["target"]["cv2"], cv2.COLOR_BGR2RGB)
            )
            image = image.resize(
                (MAPPER_PREVIEW_MAX_WIDTH, MAPPER_PREVIEW_MAX_HEIGHT), Image.LANCZOS
            )
            tk_image = ctk.CTkImage(image, size=image.size)

            target_image = ctk.CTkLabel(
                scrollable_frame,
                text=f"T-{button_num}",
                width=MAPPER_PREVIEW_MAX_WIDTH,
                height=MAPPER_PREVIEW_MAX_HEIGHT,
            )
            target_image.grid(row=button_num, column=4, padx=20, pady=10)
            target_image.configure(image=tk_image)
            target_label_dict_live[button_num] = target_image
        else:
            update_pop_live_status("Face could not be detected in last upload!")
        return map