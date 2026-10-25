import sys
import cv2
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from hand_landmark_extractor import HandLandmarkExtractor

try:
    import requests
except ImportError:
    messagebox.showerror(
        "Erro Crítico",
        "A biblioteca 'requests' é necessária.\nInstale com: pip install requests",
    )
    sys.exit(1)


COLORS = {
    "bg_main": "#1e1e1e",
    "bg_panel": "#252526",
    "fg_text": "#d4d4d4",
    "fg_highlight": "#ffffff",
    "accent": "#007acc",
    "success": "#4caf50",
    "warning": "#ff9800",
    "danger": "#f44336",
    "border": "#3e3e42",
}


class ProfessionalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ML ASL Recognizer v1.0")
        self.root.geometry("1920x1080")
        self.root.state("zoomed")  # Tenta iniciar maximizado no Windows

        self.api_url = "http://127.0.0.1:5000/predict"
        self.camera_index = 0
        self.interval = 0.2
        self.is_running = False
        self.cap = None
        self.extractor = None
        self.last_send_time = 0
        self.is_sending_request = False

        self._setup_styles()
        self._build_layout()

    def _setup_styles(self):
        self.root.configure(bg=COLORS["bg_main"])
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TFrame", background=COLORS["bg_main"])
        style.configure("Panel.TFrame", background=COLORS["bg_panel"], relief="flat")
        style.configure(
            "TLabel",
            background=COLORS["bg_panel"],
            foreground=COLORS["fg_text"],
            font=("Segoe UI", 11),
        )
        style.configure(
            "Header.TLabel",
            font=("Segoe UI", 14, "bold"),
            foreground=COLORS["fg_highlight"],
        )
        style.configure(
            "BigResult.TLabel",
            font=("Segoe UI", 60, "bold"),
            foreground=COLORS["accent"],
            background=COLORS["bg_panel"],
        )

        style.configure(
            "TEntry", fieldbackground="#3c3c3c", foreground="white", borderwidth=1
        )
        style.configure("Action.TButton", font=("Segoe UI", 11, "bold"), padding=12)
        style.map(
            "Action.TButton",
            background=[("active", COLORS["accent"]), ("!disabled", "#333333")],
            foreground=[("!disabled", "white")],
        )
        style.configure(
            "TProgressbar",
            thickness=15,
            troughcolor=COLORS["bg_main"],
            background=COLORS["accent"],
            bordercolor=COLORS["bg_panel"],
        )

    def _build_layout(self):
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True)

        # --- SIDEBAR (Esquerda)
        sidebar = ttk.Frame(main_container, style="Panel.TFrame", padding=30)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 2))

        lbl_title = ttk.Label(sidebar, text="CONTROLES", style="Header.TLabel")
        lbl_title.pack(anchor=tk.W, pady=(0, 30))

        self._create_input_group(sidebar, "API Endpoint:", self.api_url, "url")
        self._create_input_group(sidebar, "Câmera ID:", str(self.camera_index), "cam")

        ttk.Separator(sidebar, orient="horizontal").pack(fill=tk.X, pady=30)

        ttk.Label(sidebar, text="PREDIÇÃO ATUAL", style="Header.TLabel").pack(
            anchor=tk.W
        )

        self.result_card = ttk.Frame(sidebar, style="Panel.TFrame", padding=(0, 20))
        self.result_card.pack(fill=tk.X, pady=10)

        self.lbl_prediction = ttk.Label(
            self.result_card, text="--", style="BigResult.TLabel", anchor=tk.CENTER
        )
        self.lbl_prediction.pack(fill=tk.X)

        self.lbl_conf_text = ttk.Label(
            self.result_card, text="Confiança: 0%", font=("Segoe UI", 10)
        )
        self.lbl_conf_text.pack(anchor=tk.W)

        self.progress_conf = ttk.Progressbar(
            self.result_card, orient=tk.HORIZONTAL, length=100, mode="determinate"
        )
        self.progress_conf.pack(fill=tk.X, pady=(10, 0))

        ttk.Separator(sidebar, orient="horizontal").pack(fill=tk.X, pady=30)

        self.btn_start = ttk.Button(
            sidebar,
            text="▶ INICIAR SISTEMA",
            style="Action.TButton",
            command=self.start_camera,
        )
        self.btn_start.pack(fill=tk.X, pady=10)

        self.btn_stop = ttk.Button(
            sidebar,
            text="⏹ PARAR",
            style="Action.TButton",
            command=self.stop_camera,
            state=tk.DISABLED,
        )
        self.btn_stop.pack(fill=tk.X, pady=10)

        # --- ÁREA DE VÍDEO (Direita) ---
        content_area = ttk.Frame(main_container, style="TFrame")
        content_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.video_container = tk.Canvas(content_area, bg="black", highlightthickness=0)
        self.video_container.pack(fill=tk.BOTH, expand=True)

        self.video_text_id = self.video_container.create_text(
            960,
            540,
            text="Câmera Desligada",
            fill="#555",
            font=("Segoe UI", 24),
        )

        # --- STATUS BAR ---
        status_bar = ttk.Frame(self.root, style="Panel.TFrame", padding=(15, 8))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.status_canvas = tk.Canvas(
            status_bar, width=15, height=15, bg=COLORS["bg_panel"], highlightthickness=0
        )
        self.status_canvas.pack(side=tk.LEFT, padx=(0, 10))
        self.status_led = self.status_canvas.create_oval(
            2, 2, 13, 13, fill="gray", outline=""
        )

        self.lbl_status = ttk.Label(
            status_bar, text="Sistema aguardando...", font=("Segoe UI", 10)
        )
        self.lbl_status.pack(side=tk.LEFT)

        self.inputs = (
            {} if not hasattr(self, "inputs") else self.inputs
        )

    def _create_input_group(self, parent, label_text, default_val, key):
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill=tk.X, pady=8)
        ttk.Label(frame, text=label_text, font=("Segoe UI", 10)).pack(anchor=tk.W)
        entry = ttk.Entry(frame, font=("Segoe UI", 10))
        entry.insert(0, default_val)
        entry.pack(fill=tk.X, pady=(4, 0))

        if not hasattr(self, "inputs"):
            self.inputs = {}
        self.inputs[key] = entry

    def set_status(self, text, type="normal"):
        color = "gray"
        if type == "success":
            color = COLORS["success"]
        elif type == "error":
            color = COLORS["danger"]
        elif type == "active":
            color = COLORS["accent"]
        elif type == "warning":
            color = COLORS["warning"]

        self.lbl_status.config(
            text=text, foreground=COLORS["fg_text"] if type == "normal" else color
        )
        self.status_canvas.itemconfig(self.status_led, fill=color)

    def start_camera(self):
        url = self.inputs["url"].get()
        try:
            cam_idx = int(self.inputs["cam"].get())
        except ValueError:
            messagebox.showerror("Erro", "ID da câmera inválido.")
            return

        self.api_url = url
        self.set_status("Inicializando...", "active")
        self.root.update()

        try:
            self.extractor = HandLandmarkExtractor(
                static_image_mode=False, max_num_hands=1
            )
            self.cap = cv2.VideoCapture(cam_idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

            if not self.cap.isOpened():
                raise Exception(f"Falha ao abrir câmera {cam_idx}")
        except Exception as e:
            self.set_status(f"Erro: {e}", "error")
            if self.extractor:
                self.extractor.close()
            return

        self.is_running = True
        self.inputs["url"].config(state="disabled")
        self.inputs["cam"].config(state="disabled")
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.video_container.delete(self.video_text_id)

        self.set_status("Sistema Online", "success")
        self.update_loop()

    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        if self.extractor:
            self.extractor.close()

        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.inputs["url"].config(state="normal")
        self.inputs["cam"].config(state="normal")

        self.video_container.delete("all")
        w = self.video_container.winfo_width()
        h = self.video_container.winfo_height()
        self.video_text_id = self.video_container.create_text(
            w / 2, h / 2, text="Câmera Desligada", fill="#555", font=("Segoe UI", 24)
        )
        self.lbl_prediction.config(text="--", foreground=COLORS["fg_text"])
        self.progress_conf["value"] = 0
        self.set_status("Sistema Parado", "normal")

    def send_request(self, payload):
        try:
            t0 = time.time()
            resp = requests.post(self.api_url, json=payload, timeout=2.0)
            latency = (time.time() - t0) * 1000

            if resp.status_code == 200:
                data = resp.json()
                self.root.after(
                    0,
                    self.update_prediction_ui,
                    data.get("predicted_letter"),
                    data.get("confidence"),
                    latency,
                )
            else:
                self.root.after(
                    0, self.set_status, f"API Error: {resp.status_code}", "warning"
                )
        except Exception as e:
            self.root.after(0, self.set_status, f"API Falha: {str(e)[:20]}...", "error")
        finally:
            self.is_sending_request = False

    def update_prediction_ui(self, letter, confidence, latency):
        if not self.is_running:
            return

        self.lbl_prediction.config(text=letter if letter else "?")
        conf = confidence if confidence else 0.0
        pct = conf * 100

        color = (
            COLORS["success"]
            if conf > 0.8
            else (COLORS["warning"] if conf > 0.5 else COLORS["danger"])
        )
        self.lbl_prediction.config(foreground=color)
        self.progress_conf["value"] = pct
        self.lbl_conf_text.config(text=f"Confiança: {pct:.1f}%")
        self.set_status(f"Conectado | Latência: {latency:.0f}ms", "success")

    def build_payload(self, hand_data):
        df = self.extractor.hands_data_to_dataframe([hand_data])
        if df.empty:
            return {}
        return df.to_dict(orient="records")[0]

    def update_loop(self):
        if not self.is_running:
            return

        ret, frame = self.cap.read()
        if ret:

            try:
                hands_data = self.extractor.process_image_landmarks(frame)
                frame_draw = self.extractor.draw_landmarks(frame, hands_data)
            except:
                hands_data = []
                frame_draw = frame

            now = time.time()
            if hands_data and (now - self.last_send_time) >= self.interval:
                if not self.is_sending_request:
                    payload = self.build_payload(hands_data[0])
                    if payload:
                        self.is_sending_request = True
                        self.last_send_time = now
                        threading.Thread(
                            target=self.send_request,
                            args=({"landmarks": payload},),
                            daemon=True,
                        ).start()

            canvas_width = self.video_container.winfo_width()
            canvas_height = self.video_container.winfo_height()

            img_height, img_width, _ = frame_draw.shape

            if canvas_width > 1 and canvas_height > 1:
                scale = min(canvas_width / img_width, canvas_height / img_height)

                new_width = int(img_width * scale)
                new_height = int(img_height * scale)

                frame_resized = cv2.resize(
                    frame_draw, (new_width, new_height), interpolation=cv2.INTER_LINEAR
                )

                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)
                img_tk = ImageTk.PhotoImage(image=img_pil)

                self.video_container.create_image(
                    canvas_width // 2,
                    canvas_height // 2,
                    image=img_tk,
                    anchor=tk.CENTER,
                )
                self.video_container.image = (
                    img_tk
                )

        self.root.after(15, self.update_loop)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = ProfessionalApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()