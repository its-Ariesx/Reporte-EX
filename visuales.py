"""Gráficas Matplotlib embebidas en Tkinter; la paleta se inyecta por marca."""
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def clear(parent):
    for child in parent.winfo_children():
        child.destroy()


def draw(parent, state, kind, palette, mode="2d", variable="distancia_km", prediction=None):
    clear(parent)
    if not state and kind not in ("empty",):
        label(parent, "Ejecuta el pipeline para visualizar este análisis.", palette)
        return None

    fig = Figure(figsize=(8.2, 4.2), dpi=95, facecolor=palette["surface"])
    text = palette["text"]
    grid = palette["grid"]

    if kind == "overview":
        data = state.get("datos", {})
        km = state.get("kmeans", {})
        ax1 = fig.add_subplot(121)
        ax1.pie(
            [data.get("a_tiempo", 0), data.get("retrasados", 0)],
            labels=["A tiempo", "Retraso"],
            colors=[palette["green"], palette["accent"]],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"width": 0.42, "edgecolor": palette["surface"]},
            textprops={"color": text, "fontsize": 9},
        )
        ax1.set_title("Balance de entregas", color=text, fontweight="bold")
        ax2 = fig.add_subplot(122)
        profiles = km.get("perfiles", [])
        ax2.bar(
            [f"Grupo {p['cluster']}" for p in profiles],
            [p["porcentaje_retrasos"] for p in profiles],
            color=[p["color"] for p in profiles],
            width=0.58,
        )
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Retraso observado (%)", color=text)
        ax2.set_title("Riesgo por segmento", color=text, fontweight="bold")
        _style_axes([ax2], palette)

    elif kind == "data":
        data = state.get("datos", {})
        if variable == "sigmoide":
            ax = fig.add_subplot(111)
            z = np.asarray(data["sigmoide"]["z"])
            p = np.asarray(data["sigmoide"]["prob"]) * 100
            ax.plot(z, p, color=palette["accent"], lw=3)
            ax.fill_between(z, p, color=palette["accent"], alpha=0.14)
            ax.axhline(50, color=grid, ls="--", lw=1)
            ax.set(xlabel="Puntuación z", ylabel="Probabilidad de retraso (%)")
            ax.set_title("Transformación logística del riesgo", color=text, fontweight="bold")
            _style_axes([ax], palette)
        elif variable == "correlacion":
            ax = fig.add_subplot(111)
            matrix = np.asarray(data["correlacion"])
            columns = data["columnas_correlacion"]
            im = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(columns)), [c.replace("_", "\n") for c in columns], fontsize=8)
            ax.set_yticks(range(len(columns)), [c.replace("_", " ") for c in columns], fontsize=8)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", color=text, fontsize=8)
            ax.set_title("Correlación de Pearson", color=text, fontweight="bold")
            fig.colorbar(im, ax=ax, shrink=0.78)
        else:
            hist = data["histogramas"][variable]
            ax = fig.add_subplot(111)
            x = np.arange(len(hist["labels"]))
            ax.bar(x, hist["counts"], color=palette["main"], alpha=0.28, label="Envíos")
            ax.set_ylabel("Cantidad de registros", color=text)
            ax.set_xticks(x, hist["labels"], rotation=35, ha="right", fontsize=7)
            ax2 = ax.twinx()
            ax2.plot(x, hist["delay_rate"], color=palette["accent"], marker="o", lw=2.4, label="% retraso")
            ax2.set_ylabel("Retrasos (%)", color=palette["accent"])
            ax2.set_ylim(0, 100)
            ax.set_title(f"Distribución y riesgo · {variable}", color=text, fontweight="bold")
            _style_axes([ax], palette)
            ax2.tick_params(colors=palette["accent"])

    elif kind == "risk3d":
        ax = fig.add_subplot(111, projection="3d")
        distances = np.linspace(1, 1500, 32)
        preparation = np.linspace(0.1, 12, 26)
        xx, yy = np.meshgrid(distances, preparation)
        z = -3.8 + 0.85 * xx / 100 + 0.55 * (yy - 2)
        zz = 100 / (1 + np.exp(-z))
        ax.plot_surface(xx, yy, zz, cmap="viridis", linewidth=0, alpha=0.9)
        ax.set(xlabel="Distancia km", ylabel="Preparación h", zlabel="Riesgo %")
        ax.set_title("Superficie de probabilidad de retraso", color=text, fontweight="bold")
        _style_3d(ax, palette)

    elif kind == "rf":
        rf = state.get("random_forest", {})
        matrix = np.asarray(rf.get("matriz_confusion", [[0, 0], [0, 0]]))
        importances = rf.get("importancias", [])
        ax1 = fig.add_subplot(121)
        im = ax1.imshow(matrix, cmap="Blues")
        ax1.set_xticks([0, 1], ["A tiempo", "Retraso"], color=text, fontsize=8)
        ax1.set_yticks([0, 1], ["A tiempo", "Retraso"], color=text, fontsize=8)
        ax1.set_xlabel("Predicción", color=text)
        ax1.set_ylabel("Valor real", color=text)
        for i in range(2):
            for j in range(2):
                ax1.text(j, i, f"{matrix[i,j]:,}", ha="center", va="center", color="white" if matrix[i,j] > matrix.max()/2 else text)
        ax1.set_title("Matriz de confusión", color=text, fontweight="bold")
        ax2 = fig.add_subplot(122)
        ax2.barh(
            [x["variable"].replace("_", " ") for x in reversed(importances)],
            [x["valor"] * 100 for x in reversed(importances)],
            color=palette["accent"],
        )
        ax2.set_xlabel("Importancia (%)", color=text)
        ax2.set_title("Factores influyentes", color=text, fontweight="bold")
        _style_axes([ax2], palette)

    elif kind == "kmeans":
        km = state.get("kmeans", {})
        points = km.get("muestra", [])
        profiles = km.get("perfiles", [])
        is_3d = mode == "3d"
        ax = fig.add_subplot(111, projection="3d" if is_3d else None)
        for profile in profiles:
            group = [p for p in points if p["cluster"] == profile["cluster"]]
            if is_3d:
                ax.scatter(
                    [p["x"] for p in group], [p["y"] for p in group], [p["z"] for p in group],
                    s=11, alpha=0.48, color=profile["color"], label=f"Grupo {profile['cluster']}",
                )
                c = profile["centroide"]
                ax.scatter([c["distancia_km"]], [c["peso_kg"]], [c["preparacion_horas"]],
                           marker="*", s=180, color=profile["color"], edgecolors=text)
            else:
                ax.scatter(
                    [p["x"] for p in group], [p["y"] for p in group],
                    s=16, alpha=0.5, color=profile["color"], label=f"Grupo {profile['cluster']}",
                )
                c = profile["centroide"]
                ax.scatter([c["distancia_km"]], [c["peso_kg"]], marker="*", s=190,
                           color=profile["color"], edgecolors=text)
        ax.set_xlabel("Distancia (km)", color=text)
        ax.set_ylabel("Peso (kg)", color=text)
        if is_3d:
            ax.set_zlabel("Preparación (h)", color=text)
            _style_3d(ax, palette)
        else:
            _style_axes([ax], palette)
            ax.grid(color=grid, alpha=0.6)
        ax.legend(frameon=False, labelcolor=text)
        ax.set_title("K-Means · tres perfiles operativos", color=text, fontweight="bold")

    elif kind == "elbow":
        km = state.get("kmeans", {})
        elbow = km.get("elbow", {"k": [], "inercia": []})
        ax = fig.add_subplot(111)
        ax.plot(elbow["k"], elbow["inercia"], color=palette["accent"], marker="o", lw=2.5)
        ax.axvline(3, color=palette["green"], ls="--", label="k = 3 del examen")
        ax.set(xlabel="Cantidad de grupos k", ylabel="Inercia")
        ax.set_title("Método del codo", color=text, fontweight="bold")
        ax.legend(frameon=False, labelcolor=text)
        _style_axes([ax], palette)

    elif kind == "cnn":
        cnn = state.get("cnn", {})
        ax = fig.add_subplot(111)
        history = cnn.get("historial", [])
        if history:
            epochs = [x["epoca"] for x in history]
            ax.plot(epochs, [x["train_loss"] for x in history], marker="o", label="Pérdida train", color=palette["main"])
            ax.plot(epochs, [x["val_loss"] for x in history], marker="o", label="Pérdida test", color=palette["accent"])
            ax.set_xlabel("Época", color=text)
            ax.set_ylabel("Cross-entropy", color=text)
            ax.legend(frameon=False, labelcolor=text)
            ax.set_title(f"CNN · exactitud final {cnn.get('accuracy', 0):.2f}%", color=text, fontweight="bold")
            _style_axes([ax], palette)
        else:
            ax.text(0.5, 0.5, "Entrena la CNN para ver su evolución", ha="center", va="center", color=text)
            ax.axis("off")

    elif kind == "digits":
        cnn = state.get("cnn", {})
        ax = fig.add_subplot(111)
        scores = cnn.get("accuracy_por_digito", [])
        if scores:
            ax.bar(range(10), scores, color=palette["main"])
            ax.set_xticks(range(10))
            ax.set_ylim(0, 100)
            ax.set(xlabel="Dígito", ylabel="Exactitud (%)")
            ax.set_title("Desempeño por dígito", color=text, fontweight="bold")
            _style_axes([ax], palette)
        else:
            ax.text(0.5, 0.5, "Sin métricas CNN", ha="center", va="center", color=text)
            ax.axis("off")

    elif kind == "sim":
        ax = fig.add_subplot(111)
        if prediction:
            values = prediction.get("contribuciones", [])
            colors = [palette["accent"] if v["valor"] >= 0 else palette["green"] for v in values]
            ax.barh([v["nombre"] for v in values], [v["valor"] for v in values], color=colors)
            ax.axvline(0, color=text, lw=0.8)
            ax.set_title("Aportes a la puntuación logística", color=text, fontweight="bold")
            _style_axes([ax], palette)
        else:
            ax.text(0.5, 0.5, "Ajusta el envío y pulsa Calcular", ha="center", va="center", color=text)
            ax.axis("off")

    fig.tight_layout(pad=2)
    widget = FigureCanvasTkAgg(fig, master=parent)
    widget.draw()
    widget.get_tk_widget().pack(fill="both", expand=True)
    return widget


def draw_feature_maps(parent, prediction, palette):
    """Probabilidades del dígito y mapas de activación de las dos convoluciones."""
    clear(parent)
    if not prediction:
        label(parent, "Selecciona una muestra y reconoce el dígito.", palette)
        return None
    fig = Figure(figsize=(8.2, 3.6), dpi=95, facecolor=palette["surface"])
    ax = fig.add_subplot(131)
    probs = prediction["probabilidades"]
    ax.bar(range(10), probs, color=palette["main"])
    ax.set_xticks(range(10))
    ax.set_title(f"Predicción: {prediction['predicho']}", color=palette["text"], fontweight="bold")
    _style_axes([ax], palette)
    for panel, maps, title in (
        (fig.add_subplot(132), prediction.get("conv1", []), "Conv1 · filtros"),
        (fig.add_subplot(133), prediction.get("conv2", []), "Conv2 · filtros"),
    ):
        panel.set_title(title, color=palette["text"], fontweight="bold")
        if maps:
            rows = int(np.ceil(len(maps) / 4))
            panel.imshow(
                np.block([
                    [np.asarray(maps[r * 4 + c]) if r * 4 + c < len(maps) else np.zeros_like(maps[0])
                     for c in range(4)]
                    for r in range(rows)
                ]),
                cmap="magma",
                interpolation="nearest",
            )
        panel.set_xticks([])
        panel.set_yticks([])
    fig.tight_layout(pad=1.4)
    widget = FigureCanvasTkAgg(fig, master=parent)
    widget.draw()
    widget.get_tk_widget().pack(fill="both", expand=True)
    return widget


def label(parent, text, palette):
    import tkinter as tk

    tk.Label(
        parent,
        text=text,
        bg=palette["surface"],
        fg=palette["muted"],
        font=("Segoe UI", 11),
        padx=18,
        pady=24,
    ).pack(fill="both", expand=True)


def _style_axes(axes, palette):
    for ax in axes:
        ax.set_facecolor(palette["surface"])
        ax.tick_params(colors=palette["muted"], labelsize=8)
        ax.xaxis.label.set_color(palette["muted"])
        ax.yaxis.label.set_color(palette["muted"])
        for spine in ax.spines.values():
            spine.set_color(palette["grid"])
        ax.grid(color=palette["grid"], alpha=0.6, linewidth=0.7)


def _style_3d(ax, palette):
    ax.tick_params(colors=palette["muted"], labelsize=7)
    ax.xaxis.label.set_color(palette["muted"])
    ax.yaxis.label.set_color(palette["muted"])
    ax.zaxis.label.set_color(palette["muted"])
    ax.xaxis.pane.set_facecolor(palette["surface"])
    ax.yaxis.pane.set_facecolor(palette["surface"])
    ax.zaxis.pane.set_facecolor(palette["surface"])
