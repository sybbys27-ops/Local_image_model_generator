import os
import json
import tempfile
import gc
import re
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk, simpledialog

import torch
from diffusers import AutoPipelineForText2Image, DiffusionPipeline, EulerAncestralDiscreteScheduler
from huggingface_hub.constants import HF_HUB_CACHE


# ============================================================
# 지원 모델 프리셋
# ============================================================

MODEL_PRESETS = {
    "SDXL-Turbo": {
        "model_id": "stabilityai/sdxl-turbo",
        "type": "sdxl_turbo",
        "width": 512,
        "height": 512,
        "steps": 4,
        "guidance": 0.0,
        "negative_prompt": False,
        "filename_stem": "SDXL-Turbo",
    },

    "Playground v2.5": {
        "model_id": "playgroundai/playground-v2.5-1024px-aesthetic",
        "type": "playground",
        "width": 1024,
        "height": 1024,
        "steps": 50,
        "guidance": 3.0,
        "negative_prompt": True,
        "filename_stem": "playground",
    },

    "Juggernaut XL v9": {
        "model_id": "RunDiffusion/Juggernaut-XL-v9",
        "type": "juggernaut_xl",
        "width": 1024,
        "height": 1024,
        "steps": 35,
        "guidance": 5.0,
        "negative_prompt": True,
        "filename_stem": "Juggernaut-XL-v9",
    },

    "RealVisXL V5.0": {
        "model_id": "SG161222/RealVisXL_V5.0",
        "type": "realvisxl_v5",
        "width": 1024,
        "height": 1024,
        "steps": 30,
        "guidance": 4.0,
        "negative_prompt": True,
        "filename_stem": "RealVisXL_V5.0",
    },

    "LUSTIFY v2.0": {
        "model_id": "shootstuff/LUSTIFY-v2.0",
        "type": "lustify_v2",
        "width": 1024,
        "height": 1024,
        "steps": 30,
        "guidance": 5.0,
        "negative_prompt": True,
        "filename_stem": "LUSTIFY-v2.0",
    },

    "Big Lust v1.6": {
        "model_id": "John6666/big-lust-v16-sdxl",
        "type": "big_lust_v16",
        "width": 1024,
        "height": 1024,
        "steps": 30,
        "guidance": 5.0,
        "negative_prompt": True,
        "filename_stem": "big-lust-v16",
    },
    "Animagine XL 4.0": {
        "model_id": "cagliostrolab/animagine-xl-4.0",
        "type": "animagine_xl",
        "width": 1024,
        "height": 1024,
        "steps": 28,
        "guidance": 5.0,
        "negative_prompt": True,
        "filename_stem": "Animagine-XL-4.0",
    },
}


# ============================================================
# Negative Prompt 프리셋
# ============================================================

NEGATIVE_PRESETS = {
    "0. 없음": "",

    "1. 유체 역학 및 특수 질감": (
        "blurry, muddy texture, unnatural fluid shape, low detail"
    ),

    "2. 광학 및 접사/매크로 표현": (
        "blurry, out of focus subject, low detail, overexposed"
    ),

    "3. 정밀 공학 및 메카닉 구조": (
        "warped geometry, melted parts, asymmetrical structure, blurry details"
    ),

    "4. 대자연 및 광활한 스케일": (
        "blurry, distorted landscape, unnatural perspective"
    ),

    "5. 인물 및 해부학적 디테일": (
        "bad anatomy, extra fingers, missing fingers, extra limbs, distorted face, duplicate person"
    ),

    "6. 동물 및 생체 질감": (
        "deformed anatomy, extra limbs, duplicate animal, blurry fur, malformed wings"
    ),

    "7. 물리 법칙 왜곡 및 초현실/추상": (
        "blurry, low quality"
    ),

    "8. 예술 화풍 및 하이브리드 렌더링": (
        ""
    ),

    "9. 텍스트 / 포스터 / UI": (
        "misspelled text, gibberish text, blurry letters, malformed typography, unreadable text"
    ),
}


# ============================================================
# 파일명 자동 증가
# ============================================================

def get_unique_filename(folder, filename):
    name, ext = os.path.splitext(filename)

    if not ext:
        ext = ".png"

    path = os.path.join(folder, name + ext)

    if not os.path.exists(path):
        return path

    number = 1

    while True:
        new_name = f"{name}_{number:03d}{ext}"
        new_path = os.path.join(folder, new_name)

        if not os.path.exists(new_path):
            return new_path

        number += 1


# ============================================================
# Hugging Face Cache 경로
# ============================================================

def get_hf_cache_path():
    return str(HF_HUB_CACHE)


def model_cache_ready(model_id, custom=False, fp16=False):
    """Check local files only; never download or instantiate a pipeline."""
    if custom:
        snapshots = [model_id]
    else:
        repo = os.path.join(get_hf_cache_path(), "models--" + model_id.replace("/", "--"))
        try:
            with open(os.path.join(repo, "refs", "main"), encoding="utf-8") as handle:
                revision = handle.read().strip()
            snapshots = [os.path.join(repo, "snapshots", revision)]
        except OSError:
            return False
    for folder in snapshots:
        try:
            with open(os.path.join(folder, "model_index.json"), encoding="utf-8") as handle:
                index = json.load(handle)
            for name, spec in index.items():
                if name.startswith("_") or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
                    continue
                component = os.path.join(folder, name)
                if name == "scheduler":
                    required = ["scheduler_config.json"]
                elif name.startswith("tokenizer"):
                    required = ["tokenizer_config.json"]
                    if not (os.path.isfile(os.path.join(component, "tokenizer.json")) or
                            all(os.path.isfile(os.path.join(component, x)) for x in ("vocab.json", "merges.txt"))):
                        break
                elif name in ("unet", "vae", "text_encoder", "text_encoder_2", "transformer"):
                    required = ["config.json"]
                    stem = "model" if name.startswith("text_encoder") else "diffusion_pytorch_model"
                    names = [stem + ".fp16.safetensors"] if fp16 else [stem + ".safetensors"]
                    if custom:
                        names += [stem + ".bin", stem + ".fp16.safetensors"]
                    if not any(os.path.isfile(os.path.join(component, x)) and os.path.getsize(os.path.join(component, x)) > 0 for x in names):
                        break
                else:
                    if not os.path.isdir(component):
                        break
                    required = []
                if not all(os.path.isfile(os.path.join(component, x)) for x in required):
                    break
            else:
                return all(name in index for name in ("unet", "vae", "text_encoder", "text_encoder_2", "scheduler", "tokenizer", "tokenizer_2")) or custom
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return False


# ============================================================
# 모델 이름 기반 기본 파일명 만들기
# ============================================================

def make_default_filename(stem: str):
    safe = re.sub(r'[\\/:*?"<>|]', "_", stem).strip()
    if not safe:
        safe = "output"
    return f"{safe}.png"


# ============================================================
# 메인 앱
# ============================================================

class ImageGeneratorApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Local Image Model Generator")
        self.root.geometry("980x900")

        self.pipe = None
        self.model_loaded = False
        self.is_generating = False
        self.is_loading = False
        self.installing = False
        self.model_installed = False

        self.current_model_name = "SDXL-Turbo"
        self.current_model_id = MODEL_PRESETS[self.current_model_name]["model_id"]
        self.current_model_type = MODEL_PRESETS[self.current_model_name]["type"]
        self.custom_model_path = None

        self.prompt_groups = [f"Prompt-{i}" for i in range(1, 9)]
        self.prompt_group_names = {group: group for group in self.prompt_groups}
        self.prompt_slot_count = 50
        self.prompt_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_presets.json")
        self.prompt_presets = {group: [None] * self.prompt_slot_count for group in self.prompt_groups}
        self.prompt_names_file = os.path.join(os.path.dirname(self.prompt_file), "prompt_group_names.json")
        self.prompt_storage_ready = False
        self.build_ui()
        self.read_prompt_presets()
        self.read_prompt_group_names()
        self.select_prompt_group("Prompt-1")
        self.apply_model_defaults()
        self.refresh_model_state()

    # ========================================================
    # UI
    # ========================================================

    def build_ui(self):
        pad = 6

        # ----------------------------------------------------
        # Title
        # ----------------------------------------------------
        title = tk.Label(
            self.root,
            text="Local Image Model Generator",
            font=("맑은 고딕", 15, "bold")
        )
        title.pack(pady=10)

        # ----------------------------------------------------
        # Prompt
        # ----------------------------------------------------
        prompt_frame = tk.LabelFrame(self.root, text="Prompt")
        prompt_frame.pack(fill="both", padx=10, pady=pad)

        self.prompt_text = scrolledtext.ScrolledText(prompt_frame, height=7)
        self.prompt_text.pack(fill="both", expand=True, padx=5, pady=5)

        prompt_button_frame = tk.Frame(prompt_frame)
        prompt_button_frame.pack(fill="x", padx=5, pady=(0, 5))

        tk.Button(
            prompt_button_frame,
            text="Clear Prompt",
            command=self.clear_prompt
        ).pack(side="left", padx=(0, 5))

        tk.Button(
            prompt_button_frame,
            text="Paste (Ctrl+V)",
            command=self.paste_prompt
        ).pack(side="left")

        group_button_frame = tk.Frame(prompt_frame)
        group_button_frame.pack(fill="x", padx=5, pady=(0, 5))
        self.prompt_buttons = {}
        for i, group in enumerate(self.prompt_groups):
            group_button_frame.grid_columnconfigure(i, weight=1, uniform="prompt_groups")
            button = tk.Button(
                group_button_frame, text=group,
                command=lambda g=group: self.select_prompt_group(g),
                width=10, wraplength=105
            )
            button.grid(row=0, column=i, sticky="nsew", padx=2)
            self.prompt_buttons[group] = button
        self.default_button_bg = button.cget("background")
        self.default_button_fg = button.cget("foreground")

        library_frame = tk.Frame(prompt_frame)
        library_frame.pack(fill="x", padx=5, pady=(0, 5))
        self.prompt_group_var = tk.StringVar(value="Prompt-1")
        self.prompt_group_label = tk.Label(library_frame, text="Prompt-1", width=14, anchor="w")
        self.prompt_group_label.pack(side="left")
        tk.Button(library_frame, text="Rename", command=self.rename_prompt_group).pack(side="left", padx=2)
        self.prompt_library_combo = ttk.Combobox(library_frame, state="readonly", width=30, height=20)
        self.prompt_library_combo.pack(side="left", fill="x", expand=True, padx=4)
        self.prompt_library_combo.bind("<<ComboboxSelected>>", self.load_saved_prompt)
        self.prompt_save_button = tk.Button(library_frame, text="Save / Edit", command=self.save_prompt_slot)
        self.prompt_save_button.pack(side="left", padx=2)
        self.prompt_delete_button = tk.Button(library_frame, text="Delete", command=self.delete_prompt_slot)
        self.prompt_delete_button.pack(side="left", padx=2)

        # ----------------------------------------------------
        # Negative Prompt
        # ----------------------------------------------------
        negative_frame = tk.LabelFrame(self.root, text="Negative Prompt")
        negative_frame.pack(fill="both", padx=10, pady=pad)

        negative_top = tk.Frame(negative_frame)
        negative_top.pack(fill="x", padx=5, pady=(5, 0))

        tk.Label(
            negative_top,
            text="Preset"
        ).pack(side="left", padx=(0, 6))

        self.negative_preset_var = tk.StringVar(value="0. 없음")

        self.negative_combo = ttk.Combobox(
            negative_top,
            textvariable=self.negative_preset_var,
            values=list(NEGATIVE_PRESETS.keys()),
            state="readonly",
            width=36
        )
        self.negative_combo.pack(side="left")
        self.negative_combo.bind("<<ComboboxSelected>>", self.on_negative_preset_selected)

        self.negative_text = scrolledtext.ScrolledText(negative_frame, height=4)
        self.negative_text.pack(fill="both", expand=True, padx=5, pady=5)

        # 시작은 비워둠
        self.negative_text.delete("1.0", "end")

        # ----------------------------------------------------
        # Model + Settings 좌우 배치
        # ----------------------------------------------------
        middle_frame = tk.Frame(self.root)
        middle_frame.pack(fill="x", padx=10, pady=pad)

        middle_frame.grid_columnconfigure(0, weight=1)
        middle_frame.grid_columnconfigure(1, weight=1)

        # -------------------- Model --------------------
        model_frame = tk.LabelFrame(middle_frame, text="Model")
        model_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        tk.Label(model_frame, text="Preset").grid(
            row=0, column=0, padx=5, pady=5, sticky="e"
        )

        self.model_var = tk.StringVar(value="SDXL-Turbo")

        self.model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_var,
            values=list(MODEL_PRESETS.keys()),
            state="readonly",
            width=24
        )
        self.model_combo.grid(row=0, column=1, padx=5, pady=5, sticky="w")
        self.model_combo.bind("<<ComboboxSelected>>", self.on_model_selected)

        self.model_name_label = tk.Label(model_frame, text="", anchor="w", justify="left")
        self.model_name_label.grid(
            row=1, column=0, columnspan=3, padx=5, pady=(2, 2), sticky="w"
        )

        self.model_path_label = tk.Label(
            model_frame,
            text="",
            wraplength=430,
            justify="left",
            anchor="w"
        )
        self.model_path_label.grid(
            row=2, column=0, columnspan=3, padx=5, pady=(2, 4), sticky="w"
        )

        self.model_state_label = tk.Label(model_frame, text="", anchor="w")
        self.model_state_label.grid(row=3, column=0, columnspan=3, padx=5, sticky="w")
        self.change_model_button = tk.Button(
            model_frame,
            text="Change Model",
            command=self.change_model
        )
        self.change_model_button.grid(row=4, column=0, padx=5, pady=8, sticky="w")

        self.load_button = tk.Button(
            model_frame,
            text="Load Model",
            command=self.load_model_thread,
            width=14
        )
        self.load_button.grid(row=4, column=1, padx=5, pady=8, sticky="w")

        # -------------------- Settings --------------------
        settings_frame = tk.LabelFrame(middle_frame, text="Settings")
        settings_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        tk.Label(settings_frame, text="Width").grid(
            row=0, column=0, padx=5, pady=5, sticky="e"
        )
        self.width_var = tk.StringVar()
        tk.Entry(
            settings_frame,
            textvariable=self.width_var,
            width=10
        ).grid(row=0, column=1, padx=5, pady=5, sticky="w")

        tk.Label(settings_frame, text="Height").grid(
            row=0, column=2, padx=5, pady=5, sticky="e"
        )
        self.height_var = tk.StringVar()
        tk.Entry(
            settings_frame,
            textvariable=self.height_var,
            width=10
        ).grid(row=0, column=3, padx=5, pady=5, sticky="w")

        tk.Label(settings_frame, text="Steps").grid(
            row=1, column=0, padx=5, pady=5, sticky="e"
        )
        self.steps_mode_var = tk.StringVar(value="Auto")
        self.steps_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.steps_mode_var,
            values=["Auto", "Custom"],
            state="readonly",
            width=8
        )
        self.steps_combo.grid(row=1, column=1, padx=5, pady=5, sticky="w")
        self.steps_combo.bind("<<ComboboxSelected>>", self.on_steps_mode_change)

        self.steps_var = tk.StringVar()
        self.steps_entry = tk.Entry(
            settings_frame,
            textvariable=self.steps_var,
            width=8
        )
        self.steps_entry.grid(row=1, column=2, padx=5, pady=5, sticky="w")

        self.steps_info_label = tk.Label(settings_frame, text="", anchor="w")
        self.steps_info_label.grid(row=1, column=3, padx=5, pady=5, sticky="w")

        tk.Label(settings_frame, text="Guidance").grid(
            row=2, column=0, padx=5, pady=5, sticky="e"
        )
        self.guidance_var = tk.StringVar()
        tk.Entry(
            settings_frame,
            textvariable=self.guidance_var,
            width=10
        ).grid(row=2, column=1, padx=5, pady=5, sticky="w")

        tk.Label(settings_frame, text="Seed").grid(
            row=2, column=2, padx=5, pady=5, sticky="e"
        )
        self.seed_var = tk.StringVar(value="")
        tk.Entry(
            settings_frame,
            textvariable=self.seed_var,
            width=15
        ).grid(row=2, column=3, padx=5, pady=5, sticky="w")

        tk.Label(settings_frame, text="Filename").grid(
            row=3, column=0, padx=5, pady=5, sticky="e"
        )
        self.filename_var = tk.StringVar(value="output.png")
        tk.Entry(
            settings_frame,
            textvariable=self.filename_var,
            width=28
        ).grid(
            row=3, column=1, columnspan=3, padx=5, pady=5, sticky="w"
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------
        save_frame = tk.LabelFrame(self.root, text="Save")
        save_frame.pack(fill="x", padx=10, pady=pad)

        self.output_dir_var = tk.StringVar(
            value=os.path.abspath("./outputs")
        )

        tk.Entry(
            save_frame,
            textvariable=self.output_dir_var
        ).pack(
            side="left",
            fill="x",
            expand=True,
            padx=5,
            pady=5
        )

        tk.Button(
            save_frame,
            text="Browse",
            command=self.browse_output_dir
        ).pack(side="left", padx=5)

        # ----------------------------------------------------
        # Generate Buttons
        # ----------------------------------------------------
        button_frame = tk.Frame(self.root)
        button_frame.pack(fill="x", padx=10, pady=pad)

        self.generate_button = tk.Button(
            button_frame,
            text="Generate",
            command=self.generate_thread,
            width=16
        )
        self.generate_button.pack(side="left", padx=5)

        tk.Button(
            button_frame,
            text="Open Output Folder",
            command=self.open_output_folder
        ).pack(side="left", padx=5)

        # ----------------------------------------------------
        # Status
        # ----------------------------------------------------
        status_frame = tk.LabelFrame(self.root, text="Status")
        status_frame.pack(fill="both", expand=True, padx=10, pady=pad)

        self.status_text = scrolledtext.ScrolledText(status_frame, height=12)
        self.status_text.pack(fill="both", expand=True, padx=5, pady=5)

        self.log("앱 시작.")
        self.log(
            f"GPU: {torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available()
            else "GPU 없음"
        )

    # ========================================================
    # Logging
    # ========================================================

    def log(self, text):
        def _append():
            self.status_text.insert("end", text + "\n")
            self.status_text.see("end")

        self.root.after(0, _append)

    # ========================================================
    # Prompt 관련
    # ========================================================

    def read_prompt_presets(self):
        try:
            if os.path.exists(self.prompt_file):
                with open(self.prompt_file, "r", encoding="utf-8") as handle:
                    raw = json.load(handle)
                valid_groups = tuple(set(self.prompt_groups[:n]) for n in (4, 6, 8))
                if not isinstance(raw, dict) or set(raw) not in valid_groups:
                    raise ValueError("Invalid prompt groups.")
                for group in self.prompt_groups:
                    slots = raw.get(group, [])
                    if not isinstance(slots, list) or len(slots) > self.prompt_slot_count:
                        raise ValueError(f"Invalid slots: {group}")
                    for item in slots:
                        if item is not None and (
                            not isinstance(item, dict)
                            or not isinstance(item.get("title"), str)
                            or not isinstance(item.get("prompt"), str)
                        ):
                            raise ValueError(f"Invalid prompt entry: {group}")
                self.prompt_presets = {
                    group: raw.get(group, []) + [None] * (self.prompt_slot_count - len(raw.get(group, [])))
                    for group in self.prompt_groups
                }
                if raw != self.prompt_presets:
                    # Extend validated legacy slots without changing their indices or contents.
                    self.write_prompt_presets(self.prompt_presets)
            else:
                self.write_prompt_presets(self.prompt_presets)
            self.prompt_storage_ready = True
        except (OSError, ValueError, TypeError) as exc:
            self.prompt_save_button.config(state="disabled")
            self.prompt_delete_button.config(state="disabled")
            messagebox.showerror("Prompt Library", f"JSON load failed. Existing file preserved.\n{exc}")

    def write_prompt_presets(self, data):
        self.write_prompt_json(self.prompt_file, data)

    def write_prompt_json(self, path, data):
        # Atomic replacement: keep the existing JSON if writing fails.
        fd, temp_path = tempfile.mkstemp(prefix=".prompt_data-", suffix=".tmp",
                                         dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def read_prompt_group_names(self):
        if not os.path.exists(self.prompt_names_file):
            return
        try:
            with open(self.prompt_names_file, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
            if not isinstance(raw, dict) or not all(
                key in self.prompt_groups and isinstance(value, str)
                and 0 < len(value.strip()) <= 16 and "\n" not in value and "\r" not in value
                for key, value in raw.items()
            ):
                raise ValueError("Invalid group names.")
            self.prompt_group_names.update(raw)
        except (OSError, ValueError, TypeError) as exc:
            messagebox.showerror("Prompt Library", f"Group names load failed. Existing file preserved.\n{exc}")
            self.prompt_names_invalid = True

    def rename_prompt_group(self):
        if getattr(self, "prompt_names_invalid", False):
            messagebox.showwarning("Prompt Library", "Fix the group names JSON before renaming.")
            return
        group = self.prompt_group_var.get()
        name = simpledialog.askstring(
            "Rename Prompt Group", "Group name (1-16 characters):",
            initialvalue=self.prompt_group_names[group], parent=self.root
        )
        if name is None:
            return
        name = name.strip()
        if not name or len(name) > 16 or "\n" in name or "\r" in name:
            messagebox.showwarning("Prompt Library", "Enter a name of 1-16 characters.")
            return
        data = dict(self.prompt_group_names)
        data[group] = name
        try:
            self.write_prompt_json(self.prompt_names_file, data)
        except OSError as exc:
            messagebox.showerror("Prompt Library", f"Name save failed.\n{exc}")
            return
        self.prompt_group_names = data
        self.update_prompt_group_buttons()

    def update_prompt_group_buttons(self):
        group = self.prompt_group_var.get()
        self.prompt_group_label.config(text=self.prompt_group_names[group])
        for key, button in self.prompt_buttons.items():
            button.config(text=self.prompt_group_names[key])
            self.color_button(button, key == group)

    def select_prompt_group(self, group, slot=0):
        self.prompt_group_var.set(group)
        self.update_prompt_group_buttons()
        labels = [
            f"{i + 1:02d}. {item['title'] if item else '(Empty)'}"
            for i, item in enumerate(self.prompt_presets[group])
        ]
        self.prompt_library_combo.config(values=labels)
        self.prompt_library_combo.current(slot)

    def load_saved_prompt(self, event=None):
        group = self.prompt_group_var.get()
        slot = self.prompt_library_combo.current()
        if not 0 <= slot < self.prompt_slot_count:
            return
        item = self.prompt_presets[group][slot]
        if item is None:
            return
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", item["prompt"])
        self.log(f"Prompt loaded: {group} / {slot + 1:02d}")

    def save_prompt_slot(self):
        if not self.prompt_storage_ready:
            return
        group = self.prompt_group_var.get()
        slot = self.prompt_library_combo.current()
        if not 0 <= slot < self.prompt_slot_count:
            return
        prompt = self.prompt_text.get("1.0", "end-1c").strip()
        if not prompt:
            messagebox.showwarning("Prompt Library", "Prompt is empty.")
            return
        old = self.prompt_presets[group][slot]
        title = simpledialog.askstring(
            "Save Prompt", f"{group} / {slot + 1:02d} - Title:",
            initialvalue=old["title"] if old else "", parent=self.root
        )
        if title is None or not title.strip():
            return
        if old and not messagebox.askyesno("Save Prompt", "Overwrite this saved slot?"):
            return
        self.commit_prompt_slot(group, slot, {"title": title.strip(), "prompt": prompt})

    def delete_prompt_slot(self):
        if not self.prompt_storage_ready:
            return
        group = self.prompt_group_var.get()
        slot = self.prompt_library_combo.current()
        if not 0 <= slot < self.prompt_slot_count or self.prompt_presets[group][slot] is None:
            return
        if messagebox.askyesno("Delete Prompt", f"Delete {group} / {slot + 1:02d}?"):
            self.commit_prompt_slot(group, slot, None)

    def commit_prompt_slot(self, group, slot, item):
        data = {key: list(slots) for key, slots in self.prompt_presets.items()}
        data[group][slot] = item
        try:
            self.write_prompt_presets(data)
        except OSError as exc:
            messagebox.showerror("Prompt Library", f"Save failed. Existing data preserved.\n{exc}")
            return
        self.prompt_presets = data
        self.select_prompt_group(group, slot)
        self.log(f"Prompt library updated: {group} / {slot + 1:02d}")

    def clear_prompt(self):
        self.prompt_text.delete("1.0", "end")

    def paste_prompt(self):
        try:
            clip_text = self.root.clipboard_get()
            self.prompt_text.insert(tk.INSERT, clip_text)
        except tk.TclError:
            messagebox.showwarning(
                "Paste",
                "클립보드에 붙여넣을 텍스트가 없습니다."
            )

    # ========================================================
    # Negative Preset 선택
    # ========================================================

    def on_negative_preset_selected(self, event=None):
        preset_name = self.negative_preset_var.get()
        text = NEGATIVE_PRESETS.get(preset_name, "")

        self.negative_text.delete("1.0", "end")
        if text:
            self.negative_text.insert("1.0", text)

        self.log(f"Negative preset 선택: {preset_name}")

    # ========================================================
    # Model 선택
    # ========================================================

    def on_model_selected(self, event=None):
        if self.is_loading or self.is_generating:
            return
        name = self.model_var.get()
        self.current_model_name = name

        preset = MODEL_PRESETS[name]
        self.current_model_id = preset["model_id"]
        self.current_model_type = preset["type"]
        self.custom_model_path = None

        self.unload_model()
        self.apply_model_defaults()
        self.refresh_model_state()
        self.log(f"모델 선택: {name}")

    def apply_model_defaults(self):
        preset = MODEL_PRESETS.get(self.current_model_name)

        if preset:
            self.width_var.set(str(preset["width"]))
            self.height_var.set(str(preset["height"]))
            self.steps_var.set(str(preset["steps"]))
            self.guidance_var.set(str(preset["guidance"]))

            self.model_name_label.config(
                text=f"Current Model: {self.current_model_name}"
            )

            self.model_path_label.config(
                text=(
                    "Model source: " + preset["model_id"]
                    + "\nHF Cache: " + get_hf_cache_path()
                )
            )

            self.steps_info_label.config(
                text=f"Recommended: {preset['steps']}"
            )

            self.filename_var.set(
                make_default_filename(preset["filename_stem"])
            )

        self.on_steps_mode_change()

    # ========================================================
    # Steps Auto / Custom
    # ========================================================

    def on_steps_mode_change(self, event=None):
        if self.steps_mode_var.get() == "Auto":
            preset = MODEL_PRESETS.get(self.current_model_name)

            if preset:
                self.steps_var.set(str(preset["steps"]))

            self.steps_entry.config(state="disabled")
        else:
            self.steps_entry.config(state="normal")

    # ========================================================
    # Change Model
    # Diffusers 폴더 직접 선택
    # ========================================================

    def change_model(self):
        if self.is_loading or self.is_generating:
            return
        folder = filedialog.askdirectory(
            title="Diffusers 모델 폴더 선택 (model_index.json 필요)"
        )

        if not folder:
            return

        model_index = os.path.join(folder, "model_index.json")

        if not os.path.exists(model_index):
            messagebox.showerror(
                "Invalid Model",
                "선택한 폴더에 model_index.json이 없습니다.\n\n"
                "GGUF 또는 단일 .safetensors 파일은\n"
                "현재 이 GUI의 Change Model 대상이 아닙니다."
            )
            return

        self.unload_model()

        self.custom_model_path = folder
        self.current_model_name = "Custom Diffusers"
        self.current_model_type = "custom"
        self.current_model_id = folder

        self.model_name_label.config(
            text="Current Model: Custom Diffusers"
        )
        self.model_path_label.config(
            text="Model Path: " + folder
        )

        self.steps_mode_var.set("Custom")
        self.steps_entry.config(state="normal")

        folder_name = os.path.basename(folder.rstrip("\\/"))
        self.filename_var.set(make_default_filename(folder_name))

        self.refresh_model_state()
        self.log(f"사용자 모델 등록: {folder}")

    # ========================================================
    # 모델 언로드
    # ========================================================

    def unload_model(self):
        if self.pipe is not None:
            self.log("기존 모델 메모리 해제...")
            del self.pipe
            self.pipe = None

        self.model_loaded = False
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # 모델 로드
    # ========================================================

    def color_button(self, button, highlighted):
        button.config(
            background="#2676C5" if highlighted else self.default_button_bg,
            foreground="white" if highlighted else self.default_button_fg,
            activebackground="#195DA5" if highlighted else self.default_button_bg,
            activeforeground="white" if highlighted else self.default_button_fg
        )

    def refresh_model_state(self, check_cache=True, done=False):
        if check_cache:
            self.model_installed = model_cache_ready(
                self.current_model_id,
                custom=self.current_model_type == "custom",
                fp16=self.current_model_type not in ("custom", "big_lust_v16", "animagine_xl")
            )
        busy = self.is_loading or self.is_generating
        self.model_combo.config(state="disabled" if busy else "readonly")
        self.change_model_button.config(state="disabled" if busy else "normal")
        if self.is_loading:
            label = "Installing..." if self.installing else "Loading..."
        elif self.model_loaded:
            label = "Loaded"
        elif self.current_model_type == "custom" or self.model_installed:
            label = "Load Model"
        else:
            label = "Install Model"
        self.load_button.config(text=label, state="disabled" if busy or self.model_loaded else "normal")
        self.color_button(self.load_button, self.model_installed and not self.model_loaded)
        disk = "Installed" if self.model_installed else "Not installed / incomplete"
        memory = "Ready" if self.model_loaded else "Not loaded"
        self.model_state_label.config(text=f"Cache: {disk} | GPU: {memory}")
        ready = self.model_loaded and not busy
        self.generate_button.config(
            text="Generating..." if self.is_generating else ("✓ Done" if done and ready else "Generate"),
            state="normal" if ready else "disabled"
        )
        self.color_button(self.generate_button, ready)

    def load_model_thread(self):
        if self.is_loading or self.is_generating:
            return
        if self.model_loaded:
            self.log("현재 모델은 이미 로드되어 있습니다.")
            return

        self.refresh_model_state()
        self.installing = not self.model_installed and self.current_model_type != "custom"
        self.is_loading = True
        self.refresh_model_state(check_cache=False)
        threading.Thread(
            target=self.load_model,
            daemon=True
        ).start()

    def load_model(self):
        try:
            self.log(f"모델 로딩 시작: {self.current_model_name}")

            if self.current_model_type == "sdxl_turbo":
                self.pipe = AutoPipelineForText2Image.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    variant="fp16"
                )
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "playground":
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    variant="fp16"
                )
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "juggernaut_xl":
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True
                )
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "realvisxl_v5":
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True
                )
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "lustify_v2":
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True
                )
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "big_lust_v16":
                # FP16 weights use standard filenames, not an fp16 variant.
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    use_safetensors=True
                )
                from diffusers import DPMSolverMultistepScheduler
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    self.pipe.scheduler.config,
                    prediction_type="epsilon",
                    algorithm_type="dpmsolver++",
                    solver_order=2,
                    use_karras_sigmas=True
                )
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "animagine_xl":
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    use_safetensors=True
                )
                self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
                self.pipe = self.pipe.to("cuda")

            elif self.current_model_type == "custom":
                self.pipe = DiffusionPipeline.from_pretrained(
                    self.current_model_id,
                    torch_dtype=torch.float16,
                    local_files_only=True
                )
                self.pipe = self.pipe.to("cuda")

            else:
                raise ValueError("지원하지 않는 모델 타입입니다.")

            self.model_loaded = True
            self.log("모델 로딩 완료.")

        except Exception as e:
            self.model_loaded = False
            self.pipe = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.log(f"모델 로딩 실패: {e}")
            self.root.after(0, lambda msg=str(e): messagebox.showerror("Model Load Error", msg))

        finally:
            self.root.after(0, self.finish_model_load)

    def finish_model_load(self):
        self.is_loading = False
        self.installing = False
        self.refresh_model_state()

    # ========================================================
    # 이미지 생성
    # ========================================================

    def generate_thread(self):
        if self.is_generating or self.is_loading:
            return

        if not self.model_loaded:
            messagebox.showwarning(
                "Model",
                "먼저 Load Model을 눌러주세요."
            )
            return

        self.is_generating = True
        self.refresh_model_state(check_cache=False)
        threading.Thread(
            target=self.generate_image,
            daemon=True
        ).start()

    def generate_image(self):
        success = False
        try:
            prompt = self.prompt_text.get("1.0", "end").strip()
            negative_prompt = self.negative_text.get("1.0", "end").strip()

            if not prompt:
                raise ValueError("Prompt가 비어 있습니다.")

            width = int(self.width_var.get())
            height = int(self.height_var.get())
            steps = int(self.steps_var.get())
            guidance = float(self.guidance_var.get())

            seed_text = self.seed_var.get().strip()
            generator = None

            if seed_text:
                generator = (
                    torch.Generator(device="cuda")
                    .manual_seed(int(seed_text))
                )

            filename = self.filename_var.get().strip()

            if not filename:
                filename = "output.png"

            if not filename.lower().endswith(".png"):
                filename += ".png"

            output_dir = self.output_dir_var.get().strip()
            os.makedirs(output_dir, exist_ok=True)

            save_path = get_unique_filename(output_dir, filename)

            self.log(f"생성 시작: {self.current_model_name}")
            self.log(
                f"{width}x{height}, steps={steps}, guidance={guidance}"
            )

            if seed_text:
                self.log(f"Seed: {seed_text}")
            else:
                self.log("Seed: (비어 있음 / 랜덤)")

            kwargs = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
            }

            # SDXL-Turbo는 현재 negative prompt 미사용
            if (
                self.current_model_type != "sdxl_turbo"
                and negative_prompt
            ):
                kwargs["negative_prompt"] = negative_prompt

            if generator is not None:
                kwargs["generator"] = generator

            image = self.pipe(**kwargs).images[0]
            image.save(save_path)

            self.log(f"저장 완료: {save_path}")

            success = True

        except Exception as e:
            self.log(f"생성 실패: {e}")
            self.root.after(0, lambda msg=str(e): messagebox.showerror("Generation Error", msg))
        finally:
            self.root.after(0, lambda: self.finish_generation(success))

    def finish_generation(self, success):
        self.is_generating = False
        self.refresh_model_state(check_cache=False, done=success)
        if success:
            self.root.after(2000, self.clear_done_label)

    def clear_done_label(self):
        if self.generate_button.cget("text") == "✓ Done":
            self.refresh_model_state(check_cache=False)

    # ========================================================
    # Save 폴더 관련
    # ========================================================

    def browse_output_dir(self):
        folder = filedialog.askdirectory()

        if folder:
            self.output_dir_var.set(folder)

    def open_output_folder(self):
        folder = self.output_dir_var.get()
        os.makedirs(folder, exist_ok=True)
        os.startfile(folder)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageGeneratorApp(root)
    root.mainloop()
