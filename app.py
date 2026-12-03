
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import motor
import visuales


PALETTE = {
    "bg": "#edf1f5",
    "surface": "#ffffff",
    "sidebar": "#172b3a",
    "main": "#f17442",
    "accent": "#e85c35",
    "green": "#16856b",
    "text": "#172b3a",
    "muted": "#758391",
    "grid": "#dce4e9",
}
NAV = [
    ("inicio", "00", "Panel de ruta"),
    ("datos", "01", "Datos de salida"),
    ("rf", "02", "Bosque predictor"),
    ("kmeans", "03", "Zonas K-Means"),
    ("cnn", "04", "Lectura CNN"),
    ("verify", "05", "Control de calidad"),
    ("sim", "↗", "Probar un envío"),
]


class ArielDesk:
    def __init__(self, root):
        self.root = root
        self.root.title("RUTA / 42 — Consola logística de Ariel")
        self.root.geometry("1480x940")
        self.root.minsize(1180, 760)
        self.root.configure(bg=PALETTE["bg"])
        self.state = motor.load_state() or {}
        self.events = queue.Queue()
        self.page = "inicio"
        self.running = False
        self.km_mode = "2d"
        self.data_var = tk.StringVar(value="distancia_km")
        self.n_var = tk.StringVar(value="1,000,000")
        self.epochs_var = tk.StringVar(value="5")
        self.cnn_var = tk.BooleanVar(value=True)
        self._setup_style()
        self._build_shell()
        self.show("inicio")
        self.root.after(120, self._poll)

    def _setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Ariel.Horizontal.TProgressbar",
            troughcolor="#d6e0e6",
            background=PALETTE["main"],
            thickness=8,
        )
        style.configure(
            "Ariel.TCombobox",
            fieldbackground=PALETTE["surface"],
            background=PALETTE["surface"],
            foreground=PALETTE["text"],
            padding=5,
        )

    def _build_shell(self):
        self.shell = tk.Frame(self.root, bg=PALETTE["bg"])
        self.shell.pack(fill="both", expand=True)
        self.sidebar = tk.Frame(self.shell, bg=PALETTE["sidebar"], width=238)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        brand = tk.Frame(self.sidebar, bg=PALETTE["sidebar"])
        brand.pack(fill="x", padx=20, pady=(23, 28))
        tk.Label(
            brand, text="R / 42", bg=PALETTE["sidebar"], fg="#f17442",
            font=("Segoe UI", 22, "bold"),
        ).pack(anchor="w")
        tk.Label(
            brand, text="ARIEL  ·  OPERACIONES", bg=PALETTE["sidebar"], fg="#b9c9d2",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(2, 0))
        tk.Frame(self.sidebar, bg="#34505f", height=1).pack(fill="x", padx=18, pady=(0, 14))

        self.nav_buttons = {}
        for key, number, label in NAV:
            btn = tk.Button(
                self.sidebar,
                text=f"  {number}    {label}",
                anchor="w",
                bd=0,
                relief="flat",
                padx=14,
                pady=12,
                bg=PALETTE["sidebar"],
                fg="#c6d1d8",
                activebackground="#294353",
                activeforeground="white",
                font=("Segoe UI", 10, "bold"),
                command=lambda page=key: self.show(page),
            )
            btn.pack(fill="x", padx=10, pady=2)
            self.nav_buttons[key] = btn

        tk.Frame(self.sidebar, bg="#34505f", height=1).pack(fill="x", padx=18, pady=(22, 12))
        tk.Label(
            self.sidebar, text="ENTORNO LOCAL", bg=PALETTE["sidebar"], fg="#91a8b5",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=23)
        tk.Label(
            self.sidebar, text="Python · Tkinter\nModelos en esta carpeta",
            bg=PALETTE["sidebar"], fg="#d6e0e6", justify="left",
            font=("Segoe UI", 9), pady=8,
        ).pack(anchor="w", padx=23)

        self.main = tk.Frame(self.shell, bg=PALETTE["bg"])
        self.main.pack(side="left", fill="both", expand=True)
        self.header = tk.Frame(self.main, bg=PALETTE["surface"], height=82)
        self.header.pack(fill="x")
        self.header.pack_propagate(False)
        left = tk.Frame(self.header, bg=PALETTE["surface"])
        left.pack(side="left", fill="y", padx=24, pady=14)
        self.page_title = tk.Label(
            left, text="Panel de ruta", bg=PALETTE["surface"], fg=PALETTE["text"],
            font=("Segoe UI", 17, "bold"),
        )
        self.page_title.pack(anchor="w")
        tk.Label(
            left, text="Logística Mexicana  /  Unidad 3  /  ejecución local",
            bg=PALETTE["surface"], fg=PALETTE["muted"], font=("Segoe UI", 9),
        ).pack(anchor="w")

        controls = tk.Frame(self.header, bg=PALETTE["surface"])
        controls.pack(side="right", padx=18, pady=15)
        self.n_combo = ttk.Combobox(
            controls, textvariable=self.n_var, values=["10,000", "50,000", "250,000", "1,000,000"],
            width=14, state="readonly", style="Ariel.TCombobox",
        )
        self.n_combo.pack(side="left", padx=5)
        ttk.Combobox(
            controls, textvariable=self.epochs_var, values=["1", "3", "5"],
            width=4, state="readonly", style="Ariel.TCombobox",
        ).pack(side="left", padx=4)
        tk.Checkbutton(
            controls, text="CNN", variable=self.cnn_var, bg=PALETTE["surface"],
            fg=PALETTE["text"], selectcolor=PALETTE["surface"], activebackground=PALETTE["surface"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=5)
        self.run_btn = tk.Button(
            controls, text="EJECUTAR", command=self.start_pipeline,
            bg=PALETTE["main"], fg="white", activebackground="#dc6032",
            bd=0, padx=15, pady=9, font=("Segoe UI", 9, "bold"),
        )
        self.run_btn.pack(side="left", padx=(6, 0))

        self.progress = ttk.Progressbar(
            self.main, style="Ariel.Horizontal.TProgressbar", mode="determinate", maximum=100
        )
        self.progress.pack(fill="x")
        self.workarea = tk.Frame(self.main, bg=PALETTE["bg"])
        self.workarea.pack(fill="both", expand=True, padx=20, pady=(14, 7))
        self.log_panel = tk.Frame(self.main, bg="#203847", height=94)
        self.log_panel.pack(fill="x", padx=20, pady=(0, 12))
        self.log_panel.pack_propagate(False)
        tk.Label(
            self.log_panel, text="FLUJO DE TRABAJO", bg="#203847", fg="#f17442",
            font=("Consolas", 8, "bold"),
        ).pack(anchor="w", padx=12, pady=(7, 1))
        self.log_text = tk.Text(
            self.log_panel, bg="#203847", fg="#d7e4ea", insertbackground="white",
            height=3, bd=0, font=("Consolas", 8), wrap="word",
        )
        self.log_text.pack(fill="both", expand=True, padx=12, pady=(0, 7))
        self.log_text.insert("end", "Motor listo. El entrenamiento se ejecuta solo cuando pulsas EJECUTAR.")
        self.log_text.configure(state="disabled")

    def _panel(self, parent, title, subtitle=None, pad=14):
        box = tk.Frame(parent, bg=PALETTE["surface"], highlightthickness=1, highlightbackground="#dce4e9")
        box.pack_propagate(False)
        heading = tk.Frame(box, bg=PALETTE["surface"])
        heading.pack(fill="x", padx=pad, pady=(pad, 7))
        tk.Label(
            heading, text=title, bg=PALETTE["surface"], fg=PALETTE["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")
        if subtitle:
            tk.Label(
                heading, text=subtitle, bg=PALETTE["surface"], fg=PALETTE["muted"],
                font=("Segoe UI", 8),
            ).pack(anchor="w", pady=(2, 0))
        body = tk.Frame(box, bg=PALETTE["surface"])
        body.pack(fill="both", expand=True, padx=pad, pady=(0, pad))
        return box, body

    def _clear(self):
        visuales.clear(self.workarea)

    def show(self, page):
        self.page = page
        for key, button in self.nav_buttons.items():
            button.configure(
                bg="#294353" if key == page else PALETTE["sidebar"],
                fg="#ffffff" if key == page else "#c6d1d8",
            )
        titles = {
            "inicio": "Panel de ruta", "datos": "Datos de salida", "rf": "Bosque predictor",
            "kmeans": "Zonas K-Means", "cnn": "Lectura CNN", "verify": "Control de calidad",
            "sim": "Probar un envío",
        }
        self.page_title.configure(text=titles[page])
        self._clear()
        getattr(self, f"_page_{page}")()

    def _metric(self, parent, caption, value, note, color=None):
        card = tk.Frame(parent, bg=PALETTE["surface"], highlightthickness=1, highlightbackground="#dce4e9")
        tk.Label(card, text=caption.upper(), bg=PALETTE["surface"], fg=PALETTE["muted"],
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=13, pady=(11, 3))
        tk.Label(card, text=value, bg=PALETTE["surface"], fg=color or PALETTE["text"],
                 font=("Segoe UI", 21, "bold")).pack(anchor="w", padx=13)
        tk.Label(card, text=note, bg=PALETTE["surface"], fg=PALETTE["muted"],
                 font=("Segoe UI", 8)).pack(anchor="w", padx=13, pady=(1, 11))
        return card

    def _page_inicio(self):
        data = self.state.get("datos")
        rf = self.state.get("random_forest")
        km = self.state.get("kmeans")
        cnn = self.state.get("cnn", {})
        row = tk.Frame(self.workarea, bg=PALETTE["bg"])
        row.pack(fill="x", pady=(0, 12))
        total = f"{data['total_registros']:,}" if data else "—"
        metrics = [
            ("Envíos", total, "muestra activa", PALETTE["text"]),
            ("A tiempo", f"{data['porcentaje_a_tiempo']}%" if data else "—", "clase 0", PALETTE["green"]),
            ("Accuracy RF", f"{rf['metricas']['accuracy']*100:.2f}%" if rf else "—", "prueba estratificada", PALETTE["main"]),
            ("CNN MNIST", f"{cnn.get('accuracy', 0):.2f}%" if cnn.get("ejecutado") else "—", "exactitud de prueba", "#467ea0"),
        ]
        for i, values in enumerate(metrics):
            card = self._metric(row, *values)
            card.pack(side="left", fill="x", expand=True, padx=(0 if i == 0 else 8, 0))
        panel, chart = self._panel(
            self.workarea, "Ritmo de la operación",
            "El balance de clases y el riesgo observado por cluster se calculan con la corrida guardada.",
        )
        panel.pack(fill="both", expand=True)
        visuales.draw(chart, self.state, "overview", PALETTE)
        bottom = tk.Frame(self.workarea, bg=PALETTE["bg"])
        bottom.pack(fill="x", pady=(12, 0))
        for step, title, desc in [
            ("01", "Generar", "Simular los envíos y su etiqueta."),
            ("02", "Predecir", "Entrenar el bosque supervisado."),
            ("03", "Segmentar", "Encontrar tres perfiles operativos."),
            ("04", "Reconocer", "Entrenar la CNN sobre MNIST."),
        ]:
            frame = tk.Frame(bottom, bg="#e3e9ed", padx=12, pady=10)
            frame.pack(side="left", fill="x", expand=True, padx=4)
            tk.Label(frame, text=step, bg="#e3e9ed", fg=PALETTE["main"],
                     font=("Consolas", 12, "bold")).pack(anchor="w")
            tk.Label(frame, text=title, bg="#e3e9ed", fg=PALETTE["text"],
                     font=("Segoe UI", 9, "bold")).pack(anchor="w")
            tk.Label(frame, text=desc, bg="#e3e9ed", fg=PALETTE["muted"],
                     font=("Segoe UI", 8), wraplength=190, justify="left").pack(anchor="w")

    def _page_datos(self):
        data = self.state.get("datos")
        bar = tk.Frame(self.workarea, bg=PALETTE["bg"])
        bar.pack(fill="x", pady=(0, 8))
        tk.Label(bar, text="Variable a explorar", bg=PALETTE["bg"], fg=PALETTE["text"],
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(2, 8))
        options = ["distancia_km", "peso_kg", "trafico", "preparacion_horas", "paquetes", "sigmoide", "correlacion"]
        combo = ttk.Combobox(bar, textvariable=self.data_var, values=options, state="readonly", width=24)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_data_plot())
        self.data_plot = tk.Frame(self.workarea, bg=PALETTE["surface"], height=365)
        self.data_plot.pack(fill="both", expand=True, pady=(0, 10))
        panel, body = self._panel(self.workarea, "Ficha estadística", "Media · desviación · mínimo · cuartiles · máximo")
        panel.pack(fill="x")
        if data:
            columns = tk.Frame(body, bg=PALETTE["surface"])
            columns.pack(fill="x")
            for feature in motor.FEATURES:
                stat = data["stats"][feature]
                tk.Label(
                    columns,
                    text=f"{feature}\nμ {stat['mean']:.2f}  |  σ {stat['std']:.2f}\nmin {stat['min']:.2f}  ·  max {stat['max']:.2f}",
                    bg="#f4f6f7", fg=PALETTE["text"], justify="left",
                    font=("Consolas", 8), padx=9, pady=8,
                ).pack(side="left", expand=True, fill="x", padx=3)
        self._refresh_data_plot()

    def _refresh_data_plot(self):
        visuales.draw(self.data_plot, self.state, "data", PALETTE, variable=self.data_var.get())

    def _page_rf(self):
        rf = self.state.get("random_forest")
        if not rf:
            return self._empty("Random Forest", "Ejecuta el pipeline para entrenar el bosque de 100 árboles.")
        cards = tk.Frame(self.workarea, bg=PALETTE["bg"])
        cards.pack(fill="x", pady=(0, 10))
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            value = rf["metricas"][metric]
            card = self._metric(cards, metric.replace("_", " "), f"{value*100:.2f}%" if metric != "roc_auc" else f"{value:.4f}",
                                "conjunto de prueba", PALETTE["main"] if metric == "f1" else None)
            card.pack(side="left", fill="x", expand=True, padx=4)
        panel, body = self._panel(self.workarea, "Confusión e importancia", "El panel izquierdo mide errores; el derecho ordena factores por reducción de impureza.")
        panel.pack(fill="both", expand=True)
        visuales.draw(body, self.state, "rf", PALETTE)
        tree, tree_body = self._panel(self.workarea, "Reglas del árbol real #0", "Primeros niveles de la primera estimación del bosque.")
        tree.pack(fill="x", pady=(10, 0))
        text = tk.Text(tree_body, height=6, bg="#f5f7f8", fg=PALETTE["text"], bd=0,
                       font=("Consolas", 8), wrap="word")
        text.pack(fill="both", expand=True)
        text.insert("end", self._format_tree(rf["arbol"]))
        text.configure(state="disabled")

    def _format_tree(self, node, depth=0):
        prefix = "  " * depth
        if node.get("leaf"):
            return f"{prefix}→ {node['prediction']}  |  prob. retraso {node['delay']}%  |  n={node['n']:,}\n"
        line = f"{prefix}¿{node['feature']} ≤ {node['threshold']}?  |  muestra n={node['n']:,}\n"
        return line + self._format_tree(node["left"], depth + 1) + self._format_tree(node["right"], depth + 1)

    def _page_kmeans(self):
        km = self.state.get("kmeans")
        if not km:
            return self._empty("K-Means", "La actividad 3 estandariza cinco variables y crea k=3 segmentos.")
        controls = tk.Frame(self.workarea, bg=PALETTE["bg"])
        controls.pack(fill="x", pady=(0, 8))
        for mode, label in [("2d", "PLANO 2D"), ("3d", "VISTA 3D")]:
            tk.Button(
                controls, text=label, command=lambda x=mode: self._set_km_mode(x),
                bg=PALETTE["sidebar"] if self.km_mode == mode else PALETTE["surface"],
                fg="white" if self.km_mode == mode else PALETTE["text"],
                activebackground=PALETTE["main"], bd=0, padx=13, pady=7,
                font=("Segoe UI", 8, "bold"),
            ).pack(side="left", padx=3)
        self.km_plot = tk.Frame(self.workarea, bg=PALETTE["surface"], height=390)
        self.km_plot.pack(fill="both", expand=True)
        lower = tk.Frame(self.workarea, bg=PALETTE["bg"])
        lower.pack(fill="x", pady=(9, 0))
        panel, body = self._panel(lower, "Método del codo", "Inercia aproximada en k=1..6")
        panel.pack(side="left", fill="both", expand=True, padx=(0, 5))
        visuales.draw(body, self.state, "elbow", PALETTE)
        profile, pbody = self._panel(lower, "Perfiles", "Tasa observada de retrasos")
        profile.pack(side="left", fill="both", expand=True, padx=(5, 0))
        for p in km["perfiles"]:
            tk.Label(
                pbody, text=f"Grupo {p['cluster']} · {p['nombre']}  |  {p['porcentaje_retrasos']}% retraso  |  {p['cantidad']:,} envíos",
                bg=PALETTE["surface"], fg=p["color"], anchor="w", font=("Segoe UI", 8, "bold"),
            ).pack(fill="x", pady=3)
        self._refresh_km()

    def _set_km_mode(self, mode):
        self.km_mode = mode
        self.show("kmeans")

    def _refresh_km(self):
        visuales.draw(self.km_plot, self.state, "kmeans", PALETTE, mode=self.km_mode)

    def _page_cnn(self):
        cnn = self.state.get("cnn", {})
        head = tk.Frame(self.workarea, bg=PALETTE["surface"], padx=16, pady=11)
        head.pack(fill="x", pady=(0, 10))
        if cnn.get("ejecutado"):
            msg = f"MNIST · {cnn['epocas']} épocas · {cnn['dispositivo']} · exactitud {cnn['accuracy']:.2f}%"
        else:
            msg = "CNN pendiente. Activa la casilla CNN antes de ejecutar el pipeline."
        tk.Label(head, text=msg, bg=PALETTE["surface"], fg=PALETTE["text"],
                 font=("Segoe UI", 10, "bold")).pack(side="left")
        if cnn.get("ejecutado"):
            tk.Button(head, text="MUESTRA MNIST", command=self._load_mnist_sample, bg="#e7edf1",
                      fg=PALETTE["text"], bd=0, padx=10, pady=6).pack(side="right")
        upper = tk.Frame(self.workarea, bg=PALETTE["bg"])
        upper.pack(fill="both", expand=True)
        arch, abody = self._panel(upper, "Arquitectura", "Conv(1→32) → Pool → Conv(32→64) → Pool → Flatten → Dense(128) → 10 clases")
        arch.pack(side="left", fill="both", expand=True, padx=(0, 6))
        tk.Label(abody, text="Entrada 1×28×28\n↓\n32 mapas 14×14\n↓\n64 mapas 7×7\n↓\nVector 3,136 → 128 → 10 logits",
                 bg="#f4f6f7", fg=PALETTE["text"], justify="center",
                 font=("Consolas", 11), padx=14, pady=10).pack(fill="both", expand=True)
        performance, pbody = self._panel(upper, "Aprendizaje por época", "CrossEntropyLoss y exactitud de prueba")
        performance.pack(side="left", fill="both", expand=True, padx=(6, 0))
        visuales.draw(pbody, self.state, "cnn", PALETTE)

        lab = tk.Frame(self.workarea, bg=PALETTE["surface"], padx=12, pady=10)
        lab.pack(fill="both", expand=True, pady=(10, 0))
        tk.Label(lab, text="Laboratorio de dígitos · dibuja en el cuadro", bg=PALETTE["surface"],
                 fg=PALETTE["text"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        row = tk.Frame(lab, bg=PALETTE["surface"])
        row.pack(fill="both", expand=True, pady=(8, 0))
        self.digit_canvas = tk.Canvas(row, width=196, height=196, bg="#07131b", highlightthickness=0)
        self.digit_canvas.pack(side="left")
        self.digit_matrix = np.zeros((28, 28), dtype=np.uint8)
        self.digit_canvas.bind("<B1-Motion>", self._paint_digit)
        self.digit_canvas.bind("<Button-1>", self._paint_digit)
        actions = tk.Frame(row, bg=PALETTE["surface"], padx=12)
        actions.pack(side="left", fill="y")
        tk.Button(actions, text="RECONOCER", command=self._predict_digit, bg=PALETTE["main"],
                  fg="white", bd=0, padx=12, pady=8).pack(anchor="w", pady=3)
        tk.Button(actions, text="LIMPIAR", command=self._clear_digit, bg="#e7edf1",
                  fg=PALETTE["text"], bd=0, padx=12, pady=8).pack(anchor="w", pady=3)
        self.digit_result = tk.Label(actions, text="Predicción: —", bg=PALETTE["surface"],
                                     fg=PALETTE["text"], font=("Segoe UI", 10, "bold"), justify="left")
        self.digit_result.pack(anchor="w", pady=8)
        self.feature_plot = tk.Frame(row, bg=PALETTE["surface"])
        self.feature_plot.pack(side="left", fill="both", expand=True)
        if cnn.get("ejecutado"):
            extra = tk.Frame(self.workarea, bg=PALETTE["surface"], height=180)
            extra.pack(fill="x", pady=(9, 0))
            visuales.draw(extra, self.state, "digits", PALETTE)

    def _paint_digit(self, event):
        col = min(27, max(0, int(event.x / 7)))
        row = min(27, max(0, int(event.y / 7)))
        for y in range(max(0, row - 1), min(28, row + 2)):
            for x in range(max(0, col - 1), min(28, col + 2)):
                self.digit_matrix[y, x] = 255
        radius = 8
        self.digit_canvas.create_oval(event.x-radius, event.y-radius, event.x+radius, event.y+radius,
                                      fill="white", outline="white")

    def _clear_digit(self):
        self.digit_matrix = np.zeros((28, 28), dtype=np.uint8)
        self.digit_canvas.delete("all")
        self.digit_result.configure(text="Predicción: —")
        visuales.clear(self.feature_plot)

    def _load_mnist_sample(self):
        cnn = self.state.get("cnn", {})
        gallery = cnn.get("galeria", [])
        if not gallery:
            return
        sample = np.asarray(gallery[0]["pixeles"], dtype=float)
        self.digit_matrix = (sample * 255).astype(np.uint8)
        self.digit_canvas.delete("all")
        for y in range(28):
            for x in range(28):
                v = int(self.digit_matrix[y, x])
                if v > 20:
                    color = f"#{v:02x}{v:02x}{v:02x}"
                    self.digit_canvas.create_rectangle(x*7, y*7, x*7+7, y*7+7, fill=color, outline=color)
        self._predict_digit()

    def _predict_digit(self):
        try:
            model = motor.load_cnn()
            if model is None:
                raise FileNotFoundError("Primero entrena la CNN.")
            result = motor.predict_digit(model, self.digit_matrix)
            self.digit_result.configure(
                text=f"Dígito: {result['predicho']}\nConfianza: {result['confianza']:.1f}%"
            )
            visuales.draw_feature_maps(self.feature_plot, result, PALETTE)
        except Exception as exc:
            messagebox.showwarning("CNN no disponible", str(exc))

    def _page_verify(self):
        result = self.state.get("verificacion")
        if not result:
            return self._empty("Control de calidad", "La verificación aparece al final del pipeline.")
        panel, body = self._panel(self.workarea, "Aserciones de la práctica", "Los criterios se validan con assert en Python.")
        panel.pack(fill="x")
        for test in result["pruebas"]:
            color = PALETTE["green"] if test["ok"] else PALETTE["accent"]
            tk.Label(body, text=f"{'OK' if test['ok'] else 'ERROR'}   {test['nombre']}    ·    {test['regla']}",
                     bg=PALETTE["surface"], fg=color, anchor="w",
                     font=("Segoe UI", 9, "bold"), pady=5).pack(fill="x")
        artifacts, abody = self._panel(self.workarea, "Archivos creados", "Datos, modelos serializados y resultados del pipeline.")
        artifacts.pack(fill="both", expand=True, pady=(10, 0))
        text = tk.Text(abody, bg="#f4f6f7", fg=PALETTE["text"], bd=0, font=("Consolas", 8), height=9)
        text.pack(fill="both", expand=True)
        for item in result["artefactos"]:
            text.insert("end", f"{item['archivo']:<44} {item['bytes']/1024:.1f} KB\n")
        text.configure(state="disabled")

    def _page_sim(self):
        panel, body = self._panel(
            self.workarea, "Ficha de envío",
            "Evalúa el mismo registro con el bosque entrenado, K-Means y la ecuación logística.",
        )
        panel.pack(side="left", fill="y", padx=(0, 10))
        self.sim_vars = {
            "distancia_km": tk.DoubleVar(value=650),
            "peso_kg": tk.DoubleVar(value=18),
            "trafico": tk.DoubleVar(value=6),
            "preparacion_horas": tk.DoubleVar(value=5),
            "paquetes": tk.DoubleVar(value=8),
        }
        ranges = {
            "distancia_km": (1, 1500, "km"),
            "peso_kg": (0.1, 40, "kg"),
            "trafico": (1, 10, "nivel"),
            "preparacion_horas": (0.1, 12, "h"),
            "paquetes": (1, 20, "pzas"),
        }
        for key, var in self.sim_vars.items():
            lo, hi, suffix = ranges[key]
            line = tk.Frame(body, bg=PALETTE["surface"])
            line.pack(fill="x", pady=4)
            label = tk.Label(line, text=f"{motor.LABELS[key]}  {var.get():g} {suffix}",
                             bg=PALETTE["surface"], fg=PALETTE["text"], width=27, anchor="w")
            label.pack(anchor="w")
            scale = tk.Scale(
                line, from_=lo, to=hi, orient="horizontal", resolution=1 if key in ("trafico", "paquetes") else 0.1,
                variable=var, showvalue=False, length=280, bg=PALETTE["surface"],
                highlightthickness=0, troughcolor="#dce4e9", activebackground=PALETTE["main"],
            )
            scale.pack(fill="x")
            scale.configure(command=lambda value, lbl=label, v=var, s=suffix, k=key:
                            lbl.configure(text=f"{motor.LABELS[k]}  {float(value):g} {s}"))
        tk.Button(body, text="CALCULAR PREDICCIÓN", command=self._predict_shipment,
                  bg=PALETTE["main"], fg="white", bd=0, padx=13, pady=9,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(9, 0))
        result, rbody = self._panel(
            self.workarea, "Resultado del modelo", "100 votos de árboles · perfil K-Means · riesgo teórico",
        )
        result.pack(side="left", fill="both", expand=True)
        self.sim_result = tk.Label(rbody, text="", bg=PALETTE["surface"], fg=PALETTE["text"],
                                   font=("Segoe UI", 12, "bold"), justify="left")
        self.sim_result.pack(anchor="w")
        self.sim_plot = tk.Frame(rbody, bg=PALETTE["surface"])
        self.sim_plot.pack(fill="both", expand=True)

    def _predict_shipment(self):
        try:
            values = {name: var.get() for name, var in self.sim_vars.items()}
            values["trafico"] = int(values["trafico"])
            values["paquetes"] = int(values["paquetes"])
            result = motor.predict_shipment(values)
            state_km = self.state.get("kmeans", {}).get("perfiles", [])
            profile = next((p for p in state_km if p["cluster"] == result["cluster"]), None)
            result["contribuciones"] = [
                {"nombre": "Base", "valor": -3.8},
                {"nombre": "Distancia", "valor": 0.85 * values["distancia_km"] / 100},
                {"nombre": "Tráfico", "valor": 0.32 * (values["trafico"] - 5)},
                {"nombre": "Preparación", "valor": 0.55 * (values["preparacion_horas"] - 2)},
                {"nombre": "Peso", "valor": 0.08 * ((values["peso_kg"] - 20) / 5)},
                {"nombre": "Paquetes", "valor": 0.18 * (values["paquetes"] - 2)},
            ]
            self.sim_result.configure(
                text=f"{result['etiqueta']}  ·  RF {result['probabilidad']:.1f}%\n"
                     f"Votos: {result['votos_retraso']} retraso / {result['votos_a_tiempo']} a tiempo\n"
                     f"Grupo {result['cluster']} · {profile['nombre'] if profile else 'perfil no disponible'}\n"
                     f"Riesgo teórico: {result['probabilidad_teorica']:.1f}%"
            )
            visuales.draw(self.sim_plot, self.state, "sim", PALETTE, prediction=result)
        except Exception as exc:
            messagebox.showwarning("Modelos no disponibles", str(exc))

    def _empty(self, title, message):
        box = tk.Frame(self.workarea, bg=PALETTE["surface"], padx=25, pady=23)
        box.pack(fill="x", pady=7)
        tk.Label(box, text=title, bg=PALETTE["surface"], fg=PALETTE["text"],
                 font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(box, text=message, bg=PALETTE["surface"], fg=PALETTE["muted"],
                 font=("Segoe UI", 10), pady=8).pack(anchor="w")
        tk.Button(box, text="EJECUTAR PIPELINE", command=self.start_pipeline,
                  bg=PALETTE["main"], fg="white", bd=0, padx=14, pady=9).pack(anchor="w")

    def start_pipeline(self):
        if self.running:
            return
        total = int(self.n_var.get().replace(",", ""))
        epochs = int(self.epochs_var.get())
        with_cnn = bool(self.cnn_var.get())
        self.running = True
        self.run_btn.configure(state="disabled", text="PROCESANDO…")

        def worker():
            try:
                result = motor.run_pipeline(
                    total=total,
                    train_digit_model=with_cnn,
                    epochs=epochs,
                    log=lambda text: self.events.put(("log", text)),
                    progress=lambda pct, stage: self.events.put(("progress", pct, stage)),
                )
                self.events.put(("done", result))
            except Exception as exc:
                self.events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self._write_log(f"Inicio · {total:,} registros · CNN {'activa' if with_cnn else 'omitida'}.")

    def _write_log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", "\n" + text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "log":
                    self._write_log(event[1])
                elif event[0] == "progress":
                    self.progress["value"] = event[1]
                    self.root.title(f"RUTA / 42 — {event[1]}% · {event[2]}")
                elif event[0] == "done":
                    self.state = event[1]
                    self.running = False
                    self.run_btn.configure(state="normal", text="EJECUTAR")
                    self.progress["value"] = 100
                    self._write_log("Finalizado · 5 actividades procesadas.")
                    self.show(self.page)
                elif event[0] == "error":
                    self.running = False
                    self.run_btn.configure(state="normal", text="EJECUTAR")
                    self._write_log("ERROR · " + event[1])
                    messagebox.showerror("Pipeline detenido", event[1])
        except queue.Empty:
            pass
        self.root.after(120, self._poll)


if __name__ == "__main__":
    root = tk.Tk()
    app = ArielDesk(root)
    root.mainloop()
