import os
import gc
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import torch
from diffusers import (
    AutoPipelineForText2Image,
    DiffusionPipeline,
)


# ============================================================
# 지원 모델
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
    },

    "Playground v2.5": {
        "model_id": "playgroundai/playground-v2.5-1024px-aesthetic",
        "type": "playground",
        "width": 1024,
        "height": 1024,
        "steps": 50,
        "guidance": 3.0,
        "negative_prompt": True,
    },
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
# Hugging Face Cache 위치
# ============================================================

def get_hf_cache_path():
    hf_home = os.environ.get("HF_HOME")

    if hf_home:
        return os.path.join(hf_home, "hub")

    return os.path.expanduser(
        "~/.cache/huggingface/hub"
    )


# ============================================================
# Main App
# ============================================================

class ImageGeneratorApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Local Image Model Generator"
        )

        self.root.geometry(
            "820x900"
        )

        self.pipe = None

        self.model_loaded = False

        self.is_generating = False

        self.current_model_name = "SDXL-Turbo"

        self.current_model_id = (
            MODEL_PRESETS[
                self.current_model_name
            ]["model_id"]
        )

        self.current_model_type = (
            MODEL_PRESETS[
                self.current_model_name
            ]["type"]
        )

        self.custom_model_path = None

        self.build_ui()

        self.apply_model_defaults()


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

        title.pack(
            pady=10
        )


        # ----------------------------------------------------
        # Prompt
        # ----------------------------------------------------

        prompt_frame = tk.LabelFrame(
            self.root,
            text="Prompt"
        )

        prompt_frame.pack(
            fill="both",
            padx=10,
            pady=pad
        )

        self.prompt_text = scrolledtext.ScrolledText(
            prompt_frame,
            height=7
        )

        self.prompt_text.pack(
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )

        prompt_button_frame = tk.Frame(
            prompt_frame
        )

        prompt_button_frame.pack(
            fill="x",
            padx=5,
            pady=(0, 5)
        )

        tk.Button(
            prompt_button_frame,
            text="Clear Prompt",
            command=self.clear_prompt
        ).pack(
            side="left"
        )


        # ----------------------------------------------------
        # Negative Prompt
        # ----------------------------------------------------

        negative_frame = tk.LabelFrame(
            self.root,
            text="Negative Prompt"
        )

        negative_frame.pack(
            fill="both",
            padx=10,
            pady=pad
        )

        self.negative_text = (
            scrolledtext.ScrolledText(
                negative_frame,
                height=3
            )
        )

        self.negative_text.pack(
            fill="both",
            padx=5,
            pady=5
        )

        self.negative_text.insert(
            "1.0",
            "blurry, low quality, "
            "extra people, duplicate person, "
            "distorted anatomy, "
            "messy composition"
        )


        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model_frame = tk.LabelFrame(
            self.root,
            text="Model"
        )

        model_frame.pack(
            fill="x",
            padx=10,
            pady=pad
        )


        tk.Label(
            model_frame,
            text="Preset"
        ).grid(
            row=0,
            column=0,
            padx=5,
            pady=5,
            sticky="e"
        )


        self.model_var = tk.StringVar(
            value="SDXL-Turbo"
        )


        self.model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_var,
            values=list(MODEL_PRESETS.keys()),
            state="readonly",
            width=28
        )

        self.model_combo.grid(
            row=0,
            column=1,
            padx=5,
            pady=5,
            sticky="w"
        )

        self.model_combo.bind(
            "<<ComboboxSelected>>",
            self.on_model_selected
        )


        self.model_name_label = tk.Label(
            model_frame,
            text=""
        )

        self.model_name_label.grid(
            row=1,
            column=0,
            columnspan=4,
            padx=5,
            sticky="w"
        )


        self.model_path_label = tk.Label(
            model_frame,
            text="",
            wraplength=760,
            justify="left"
        )

        self.model_path_label.grid(
            row=2,
            column=0,
            columnspan=4,
            padx=5,
            pady=3,
            sticky="w"
        )


        tk.Button(
            model_frame,
            text="Change Model",
            command=self.change_model
        ).grid(
            row=3,
            column=0,
            padx=5,
            pady=8
        )


        self.load_button = tk.Button(
            model_frame,
            text="Load Model",
            command=self.load_model_thread,
            width=15
        )

        self.load_button.grid(
            row=3,
            column=1,
            padx=5,
            pady=8
        )


        # ----------------------------------------------------
        # Settings
        # ----------------------------------------------------

        settings_frame = tk.LabelFrame(
            self.root,
            text="Settings"
        )

        settings_frame.pack(
            fill="x",
            padx=10,
            pady=pad
        )


        # Width

        tk.Label(
            settings_frame,
            text="Width"
        ).grid(
            row=0,
            column=0,
            padx=5,
            pady=5
        )

        self.width_var = tk.StringVar()

        tk.Entry(
            settings_frame,
            textvariable=self.width_var,
            width=10
        ).grid(
            row=0,
            column=1
        )


        # Height

        tk.Label(
            settings_frame,
            text="Height"
        ).grid(
            row=0,
            column=2,
            padx=5
        )

        self.height_var = tk.StringVar()

        tk.Entry(
            settings_frame,
            textvariable=self.height_var,
            width=10
        ).grid(
            row=0,
            column=3
        )


        # Steps Mode

        tk.Label(
            settings_frame,
            text="Steps"
        ).grid(
            row=1,
            column=0,
            padx=5,
            pady=5
        )


        self.steps_mode_var = tk.StringVar(
            value="Auto"
        )


        self.steps_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.steps_mode_var,
            values=["Auto", "Custom"],
            state="readonly",
            width=8
        )

        self.steps_combo.grid(
            row=1,
            column=1,
            sticky="w"
        )

        self.steps_combo.bind(
            "<<ComboboxSelected>>",
            self.on_steps_mode_change
        )


        self.steps_var = tk.StringVar()

        self.steps_entry = tk.Entry(
            settings_frame,
            textvariable=self.steps_var,
            width=8
        )

        self.steps_entry.grid(
            row=1,
            column=1,
            padx=(90, 0),
            sticky="w"
        )


        self.steps_info_label = tk.Label(
            settings_frame,
            text=""
        )

        self.steps_info_label.grid(
            row=1,
            column=2,
            columnspan=2,
            sticky="w"
        )


        # Guidance

        tk.Label(
            settings_frame,
            text="Guidance"
        ).grid(
            row=2,
            column=0,
            padx=5,
            pady=5
        )

        self.guidance_var = tk.StringVar()

        tk.Entry(
            settings_frame,
            textvariable=self.guidance_var,
            width=10
        ).grid(
            row=2,
            column=1,
            sticky="w"
        )


        # Seed

        tk.Label(
            settings_frame,
            text="Seed"
        ).grid(
            row=2,
            column=2,
            padx=5
        )

        self.seed_var = tk.StringVar(
            value=""
        )

        tk.Entry(
            settings_frame,
            textvariable=self.seed_var,
            width=15
        ).grid(
            row=2,
            column=3
        )


        # Filename

        tk.Label(
            settings_frame,
            text="Filename"
        ).grid(
            row=3,
            column=0,
            padx=5,
            pady=5
        )

        self.filename_var = tk.StringVar(
            value="output.png"
        )

        tk.Entry(
            settings_frame,
            textvariable=self.filename_var,
            width=25
        ).grid(
            row=3,
            column=1,
            columnspan=2,
            sticky="w"
        )


        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        save_frame = tk.LabelFrame(
            self.root,
            text="Save"
        )

        save_frame.pack(
            fill="x",
            padx=10,
            pady=pad
        )


        self.output_dir_var = tk.StringVar(
            value=os.path.abspath(
                "./outputs"
            )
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
        ).pack(
            side="left",
            padx=5
        )


        # ----------------------------------------------------
        # Generate Buttons
        # ----------------------------------------------------

        button_frame = tk.Frame(
            self.root
        )

        button_frame.pack(
            fill="x",
            padx=10,
            pady=pad
        )


        self.generate_button = tk.Button(
            button_frame,
            text="Generate",
            command=self.generate_thread,
            width=15
        )

        self.generate_button.pack(
            side="left",
            padx=5
        )


        tk.Button(
            button_frame,
            text="Open Output Folder",
            command=self.open_output_folder
        ).pack(
            side="left",
            padx=5
        )


        # ----------------------------------------------------
        # Status
        # ----------------------------------------------------

        status_frame = tk.LabelFrame(
            self.root,
            text="Status"
        )

        status_frame.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=pad
        )


        self.status_text = (
            scrolledtext.ScrolledText(
                status_frame,
                height=12
            )
        )

        self.status_text.pack(
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )


        self.log(
            "앱 시작."
        )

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

            self.status_text.insert(
                "end",
                text + "\n"
            )

            self.status_text.see(
                "end"
            )

        self.root.after(
            0,
            _append
        )


    # ========================================================
    # Prompt
    # ========================================================

    def clear_prompt(self):

        self.prompt_text.delete(
            "1.0",
            "end"
        )


    # ========================================================
    # Preset Model
    # ========================================================

    def on_model_selected(self, event=None):

        name = self.model_var.get()

        self.current_model_name = name

        preset = MODEL_PRESETS[name]

        self.current_model_id = (
            preset["model_id"]
        )

        self.current_model_type = (
            preset["type"]
        )

        self.custom_model_path = None

        self.unload_model()

        self.apply_model_defaults()

        self.log(
            f"모델 선택: {name}"
        )


    # ========================================================
    # Apply Defaults
    # ========================================================

    def apply_model_defaults(self):

        preset = MODEL_PRESETS.get(
            self.current_model_name
        )

        if preset:

            self.width_var.set(
                str(preset["width"])
            )

            self.height_var.set(
                str(preset["height"])
            )

            self.steps_var.set(
                str(preset["steps"])
            )

            self.guidance_var.set(
                str(preset["guidance"])
            )

            self.model_name_label.config(
                text=(
                    f"Current Model: "
                    f"{self.current_model_name}"
                )
            )

            self.model_path_label.config(
                text=(
                    "Model source: "
                    + preset["model_id"]
                    + "\nHF Cache: "
                    + get_hf_cache_path()
                )
            )

            self.steps_info_label.config(
                text=(
                    f"Recommended: "
                    f"{preset['steps']} steps"
                )
            )

        self.on_steps_mode_change()


    # ========================================================
    # Steps Auto/Custom
    # ========================================================

    def on_steps_mode_change(
        self,
        event=None
    ):

        if self.steps_mode_var.get() == "Auto":

            preset = MODEL_PRESETS.get(
                self.current_model_name
            )

            if preset:

                self.steps_var.set(
                    str(
                        preset["steps"]
                    )
                )

            self.steps_entry.config(
                state="disabled"
            )

        else:

            self.steps_entry.config(
                state="normal"
            )


    # ========================================================
    # Change Model
    # Local Diffusers directory only
    # ========================================================

    def change_model(self):

        folder = filedialog.askdirectory(
            title=(
                "Diffusers 모델 폴더 선택 "
                "(model_index.json 필요)"
            )
        )

        if not folder:
            return

        model_index = os.path.join(
            folder,
            "model_index.json"
        )

        if not os.path.exists(
            model_index
        ):

            messagebox.showerror(
                "Invalid Model",
                "선택한 폴더에 "
                "model_index.json이 없습니다.\n\n"
                "GGUF 또는 단일 safetensors 파일은 "
                "현재 이 GUI의 Change Model 대상이 아닙니다."
            )

            return

        self.unload_model()

        self.custom_model_path = folder

        self.current_model_name = (
            "Custom Diffusers"
        )

        self.current_model_type = (
            "custom"
        )

        self.current_model_id = folder

        self.model_name_label.config(
            text=(
                "Current Model: "
                "Custom Diffusers"
            )
        )

        self.model_path_label.config(
            text=(
                "Model Path: "
                + folder
            )
        )

        self.steps_mode_var.set(
            "Custom"
        )

        self.steps_entry.config(
            state="normal"
        )

        self.log(
            f"사용자 모델 등록: {folder}"
        )


    # ========================================================
    # Unload Model
    # ========================================================

    def unload_model(self):

        if self.pipe is not None:

            self.log(
                "기존 모델 메모리 해제..."
            )

            del self.pipe

            self.pipe = None

        self.model_loaded = False

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


    # ========================================================
    # Load Model Thread
    # ========================================================

    def load_model_thread(self):

        if self.model_loaded:

            self.log(
                "현재 모델은 이미 로드되어 있습니다."
            )

            return

        threading.Thread(
            target=self.load_model,
            daemon=True
        ).start()


    # ========================================================
    # Load Model
    # ========================================================

    def load_model(self):

        try:

            self.root.after(
                0,
                lambda: self.load_button.config(
                    text="Loading...",
                    state="disabled"
                )
            )

            self.log(
                f"모델 로딩 시작: "
                f"{self.current_model_name}"
            )


            # -----------------------------------------------
            # SDXL Turbo
            # -----------------------------------------------

            if (
                self.current_model_type
                == "sdxl_turbo"
            ):

                self.pipe = (
                    AutoPipelineForText2Image
                    .from_pretrained(
                        self.current_model_id,
                        torch_dtype=torch.float16,
                        variant="fp16"
                    )
                )

                self.pipe = self.pipe.to(
                    "cuda"
                )


            # -----------------------------------------------
            # Playground v2.5
            # -----------------------------------------------

            elif (
                self.current_model_type
                == "playground"
            ):

                self.pipe = (
                    DiffusionPipeline
                    .from_pretrained(
                        self.current_model_id,
                        torch_dtype=torch.float16,
                        variant="fp16"
                    )
                )

                self.pipe = self.pipe.to(
                    "cuda"
                )


            # -----------------------------------------------
            # Custom Diffusers Directory
            # -----------------------------------------------

            elif (
                self.current_model_type
                == "custom"
            ):

                self.pipe = (
                    DiffusionPipeline
                    .from_pretrained(
                        self.current_model_id,
                        torch_dtype=torch.float16,
                        local_files_only=True
                    )
                )

                self.pipe = self.pipe.to(
                    "cuda"
                )


            else:

                raise ValueError(
                    "지원하지 않는 모델 타입입니다."
                )


            self.model_loaded = True

            self.log(
                "모델 로딩 완료."
            )


        except Exception as e:

            self.log(
                f"모델 로딩 실패: {e}"
            )

            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Model Load Error",
                    str(e)
                )
            )


        finally:

            self.root.after(
                0,
                lambda: self.load_button.config(
                    text="Load Model",
                    state="normal"
                )
            )


    # ========================================================
    # Generate
    # ========================================================

    def generate_thread(self):

        if self.is_generating:
            return

        if not self.model_loaded:

            messagebox.showwarning(
                "Model",
                "먼저 Load Model을 눌러주세요."
            )

            return


        threading.Thread(
            target=self.generate_image,
            daemon=True
        ).start()


    # ========================================================
    # Generate Image
    # ========================================================

    def generate_image(self):

        try:

            self.is_generating = True

            self.root.after(
                0,
                lambda: self.generate_button.config(
                    text="Generating...",
                    state="disabled"
                )
            )


            prompt = self.prompt_text.get(
                "1.0",
                "end"
            ).strip()


            negative_prompt = (
                self.negative_text.get(
                    "1.0",
                    "end"
                ).strip()
            )


            if not prompt:

                raise ValueError(
                    "Prompt가 비어 있습니다."
                )


            width = int(
                self.width_var.get()
            )

            height = int(
                self.height_var.get()
            )

            steps = int(
                self.steps_var.get()
            )

            guidance = float(
                self.guidance_var.get()
            )


            seed_text = (
                self.seed_var.get().strip()
            )


            generator = None

            if seed_text:

                generator = (
                    torch.Generator(
                        device="cuda"
                    ).manual_seed(
                        int(seed_text)
                    )
                )


            filename = (
                self.filename_var.get()
                .strip()
            )

            if not filename:

                filename = "output.png"

            if not filename.lower().endswith(
                ".png"
            ):

                filename += ".png"


            output_dir = (
                self.output_dir_var.get()
                .strip()
            )

            os.makedirs(
                output_dir,
                exist_ok=True
            )


            save_path = (
                get_unique_filename(
                    output_dir,
                    filename
                )
            )


            self.log(
                f"생성 시작: "
                f"{self.current_model_name}"
            )

            self.log(
                f"{width}x{height}, "
                f"steps={steps}, "
                f"guidance={guidance}"
            )


            kwargs = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
            }


            # SDXL-Turbo는 공식적으로
            # negative prompt를 사용하지 않음
            if (
                self.current_model_type
                != "sdxl_turbo"
                and negative_prompt
            ):

                kwargs[
                    "negative_prompt"
                ] = negative_prompt


            if generator is not None:

                kwargs[
                    "generator"
                ] = generator


            image = self.pipe(
                **kwargs
            ).images[0]


            image.save(
                save_path
            )


            self.log(
                f"저장 완료: {save_path}"
            )


            # 팝업 대신 Generate 버튼으로 완료 표시

            self.root.after(
                0,
                lambda: self.generate_button.config(
                    text="✓ Done",
                    state="normal"
                )
            )


            self.root.after(
                2000,
                lambda: self.generate_button.config(
                    text="Generate"
                )
            )


        except Exception as e:

            self.log(
                f"생성 실패: {e}"
            )

            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Generation Error",
                    str(e)
                )
            )


        finally:

            self.is_generating = False


    # ========================================================
    # Browse Output
    # ========================================================

    def browse_output_dir(self):

        folder = (
            filedialog.askdirectory()
        )

        if folder:

            self.output_dir_var.set(
                folder
            )


    # ========================================================
    # Open Folder
    # ========================================================

    def open_output_folder(self):

        folder = (
            self.output_dir_var.get()
        )

        os.makedirs(
            folder,
            exist_ok=True
        )

        os.startfile(
            folder
        )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ImageGeneratorApp(
        root
    )

    root.mainloop()