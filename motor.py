"""Motor de datos y modelos. Autónomo por carpeta; no escribe fuera de Ariel/."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DIR_DATOS = ROOT / "datos"
DIR_MODELOS = ROOT / "modelos"
DIR_RESULTADOS = ROOT / "resultados"
RUTA_ESTADO = DIR_RESULTADOS / "estado.json"
FEATURES = ["distancia_km", "peso_kg", "trafico", "preparacion_horas", "paquetes"]
LABELS = {
    "distancia_km": "Distancia (km)",
    "peso_kg": "Peso (kg)",
    "trafico": "Tráfico (1-10)",
    "preparacion_horas": "Preparación (h)",
    "paquetes": "Paquetes",
}
SEED = 42


def ensure_dirs():
    for path in (DIR_DATOS, DIR_MODELOS, DIR_RESULTADOS):
        path.mkdir(parents=True, exist_ok=True)


def risk_probability(distancia_km, peso_kg, trafico, preparacion_horas, paquetes):
    z = (
        -3.8
        + 0.85 * (np.asarray(distancia_km) / 100.0)
        + 0.32 * (np.asarray(trafico) - 5.0)
        + 0.55 * (np.asarray(preparacion_horas) - 2.0)
        + 0.08 * ((np.asarray(peso_kg) - 20.0) / 5.0)
        + 0.18 * (np.asarray(paquetes) - 2.0)
    )
    return z, 1.0 / (1.0 + np.exp(-z))


def generate_data(total=1_000_000, log=print):
    """Actividad 1: simula las mismas variables y la misma etiqueta logística."""
    start = time.time()
    ensure_dirs()
    rng = np.random.default_rng(SEED)
    log(f"[01] Generando {total:,} envíos sintéticos...")
    values = {
        "distancia_km": rng.uniform(1, 1500, total),
        "peso_kg": rng.uniform(0.1, 40, total),
        "trafico": rng.integers(1, 11, total),
        "preparacion_horas": rng.uniform(0.1, 12, total),
        "paquetes": rng.integers(1, 21, total),
    }
    _, prob = risk_probability(**values)
    values["retraso"] = (rng.random(total) < prob).astype(np.int8)
    df = pd.DataFrame(values)
    df.to_csv(DIR_DATOS / "envios_logistica.csv", index=False)

    histograms = {}
    bins_by_column = {
        "distancia_km": 15,
        "peso_kg": 15,
        "trafico": 10,
        "preparacion_horas": 12,
        "paquetes": 10,
    }
    for col, n_bins in bins_by_column.items():
        counts, edges = np.histogram(df[col], bins=n_bins)
        ids = np.clip(np.digitize(df[col], edges) - 1, 0, n_bins - 1)
        delay_rates = [
            round(float(df.retraso.to_numpy()[ids == i].mean() * 100), 2)
            if np.any(ids == i)
            else 0.0
            for i in range(n_bins)
        ]
        histograms[col] = {
            "labels": [f"{edges[i]:.0f}–{edges[i + 1]:.0f}" for i in range(n_bins)],
            "counts": [int(x) for x in counts],
            "delay_rate": delay_rates,
        }

    desc = df.describe().round(3)
    stats = {
        col: {
            key: float(desc.loc[key, col])
            for key in ("mean", "std", "min", "25%", "50%", "75%", "max")
        }
        for col in FEATURES + ["retraso"]
    }
    corr = df[FEATURES + ["retraso"]].corr().round(3)
    z_points = np.linspace(-8, 12, 41)
    summary = {
        "total_registros": int(total),
        "a_tiempo": int((df.retraso == 0).sum()),
        "retrasados": int((df.retraso == 1).sum()),
        "porcentaje_a_tiempo": round(float((df.retraso == 0).mean() * 100), 2),
        "porcentaje_retraso": round(float(df.retraso.mean() * 100), 2),
        "nulos": int(df.isnull().sum().sum()),
        "stats": stats,
        "histogramas": histograms,
        "correlacion": corr.values.tolist(),
        "columnas_correlacion": corr.columns.tolist(),
        "sigmoide": {
            "z": z_points.tolist(),
            "prob": (1 / (1 + np.exp(-z_points))).tolist(),
        },
        "muestra": df.head(10).round(2).to_dict(orient="records"),
        "tiempo_seg": round(time.time() - start, 2),
    }
    log(
        f"[01] Dataset listo: {summary['porcentaje_retraso']}% con retraso; "
        f"guardado en datos/envios_logistica.csv ({summary['tiempo_seg']} s)."
    )
    return df, summary


def train_random_forest(df, log=print):
    """Actividad 2: clasificador supervisado con parámetros equivalentes al examen."""
    start = time.time()
    log("[02] Separando datos 80/20 y entrenando bosque de 100 árboles...")
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df.retraso,
        test_size=0.20,
        random_state=SEED,
        stratify=df.retraso,
    )
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, proba)
    ids = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
    edges = np.linspace(0, 1, 21)
    h0, _ = np.histogram(proba[y_test.to_numpy() == 0], bins=edges)
    h1, _ = np.histogram(proba[y_test.to_numpy() == 1], bins=edges)
    joblib.dump(model, DIR_MODELOS / "random_forest.joblib")

    result = {
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "metricas": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
        },
        "matriz_confusion": cm.tolist(),
        "importancias": [
            {"variable": name, "valor": float(val)}
            for name, val in sorted(
                zip(FEATURES, model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        ],
        "curva_roc": {
            "fpr": fpr[ids].tolist(),
            "tpr": tpr[ids].tolist(),
        },
        "probabilidades": {
            "labels": [f"{edges[i]:.0%}–{edges[i + 1]:.0%}" for i in range(20)],
            "a_tiempo": h0.tolist(),
            "retrasado": h1.tolist(),
        },
        "reporte": classification_report(y_test, pred, zero_division=0),
        "arbol": _tree_sample(model),
        "tiempo_seg": round(time.time() - start, 2),
    }
    log(
        f"[02] RF listo: accuracy={result['metricas']['accuracy']:.3f}, "
        f"F1={result['metricas']['f1']:.3f}, AUC={result['metricas']['roc_auc']:.3f}."
    )
    return model, result


def _tree_sample(model, max_depth=3):
    tree = model.estimators_[0].tree_

    def walk(node_id, depth):
        vals = tree.value[node_id][0]
        total = float(vals.sum())
        node = {
            "id": int(node_id),
            "n": int(tree.n_node_samples[node_id]),
            "delay": round(float(vals[1] / total * 100), 1) if total else 0.0,
        }
        is_leaf = tree.children_left[node_id] == tree.children_right[node_id]
        if is_leaf or depth >= max_depth:
            node["leaf"] = True
            node["prediction"] = "Retrasado" if int(np.argmax(vals)) else "A tiempo"
            return node
        node["leaf"] = False
        node["feature"] = FEATURES[int(tree.feature[node_id])]
        node["threshold"] = round(float(tree.threshold[node_id]), 2)
        node["left"] = walk(int(tree.children_left[node_id]), depth + 1)
        node["right"] = walk(int(tree.children_right[node_id]), depth + 1)
        return node

    return walk(0, 0)


def train_kmeans(df, log=print):
    """Actividad 3: estandarización, K-Means k=3, perfiles y proyección PCA."""
    start = time.time()
    log("[03] Estandarizando variables y ajustando K-Means (k=3)...")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[FEATURES])
    model = KMeans(n_clusters=3, random_state=SEED, n_init=10)
    df["cluster"] = model.fit_predict(x_scaled)
    grouped = df.groupby("cluster")
    profiles = grouped[FEATURES + ["retraso"]].mean()
    profiles["porcentaje_retrasos"] = grouped.retraso.mean() * 100
    profile_order = profiles.porcentaje_retrasos.sort_values().index.tolist()
    tier_names = [
        ("Operación fluida", "#16856b"),
        ("Ruta estándar", "#df9225"),
        ("Zona de atención", "#d84a4a"),
    ]
    counts = df.cluster.value_counts().sort_index()
    centroid_original = scaler.inverse_transform(model.cluster_centers_)
    profile_list = []
    for rank, cluster_id in enumerate(profile_order):
        name, color = tier_names[min(rank, 2)]
        row = profiles.loc[cluster_id]
        profile_list.append(
            {
                "cluster": int(cluster_id),
                "nombre": name,
                "color": color,
                "cantidad": int(counts[cluster_id]),
                "porcentaje": round(float(counts[cluster_id] / len(df) * 100), 2),
                "porcentaje_retrasos": round(float(row.porcentaje_retrasos), 2),
                **{f: round(float(row[f]), 2) for f in FEATURES},
                "centroide": {
                    f: round(float(centroid_original[int(cluster_id), i]), 2)
                    for i, f in enumerate(FEATURES)
                },
            }
        )

    # PCA for visualization only. Keep the fitted model in the original standardized space.
    rng = np.random.default_rng(SEED)
    sample_ids = rng.choice(len(df), size=min(1500, len(df)), replace=False)
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(x_scaled[sample_ids])
    sample = df.iloc[sample_ids]
    points = [
        {
            "x": float(row.distancia_km),
            "y": float(row.peso_kg),
            "z": float(row.preparacion_horas),
            "trafico": int(row.trafico),
            "paquetes": int(row.paquetes),
            "cluster": int(row.cluster),
            "retraso": int(row.retraso),
            "pc1": float(coords[i, 0]),
            "pc2": float(coords[i, 1]),
        }
        for i, (_, row) in enumerate(sample.iterrows())
    ]

    # Elbow curve on a bounded sample, as in the original implementation.
    elbow_ids = rng.choice(len(df), size=min(25_000, len(df)), replace=False)
    elbow_x = x_scaled[elbow_ids]
    elbow = {"k": [], "inercia": []}
    for k in range(1, 7):
        temp = KMeans(n_clusters=k, random_state=SEED, n_init=5).fit(elbow_x)
        elbow["k"].append(k)
        elbow["inercia"].append(float(temp.inertia_))

    joblib.dump(model, DIR_MODELOS / "kmeans.joblib")
    joblib.dump(scaler, DIR_MODELOS / "escalador.joblib")
    profiles.to_csv(DIR_RESULTADOS / "perfil_clusters.csv")
    df.to_csv(DIR_RESULTADOS / "envios_segmentados.csv", index=False)
    result = {
        "n_clusters": 3,
        "inercia": float(model.inertia_),
        "pca_varianza": (pca.explained_variance_ratio_ * 100).tolist(),
        "perfiles": sorted(profile_list, key=lambda p: p["cluster"]),
        "muestra": points,
        "elbow": elbow,
        "tiempo_seg": round(time.time() - start, 2),
    }
    log(f"[03] Clustering listo: inercia={result['inercia']:.1f}; CSV segmentado guardado.")
    return model, scaler, result


def _make_cnn():
    import torch.nn as nn

    class RedCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.pool = nn.MaxPool2d(2)
            self.relu = nn.ReLU()
            self.fc1 = nn.Linear(64 * 7 * 7, 128)
            self.fc2 = nn.Linear(128, 10)

        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            return self.fc2(self.relu(self.fc1(x)))

        def with_maps(self, x):
            m1 = self.pool(self.relu(self.conv1(x)))
            m2 = self.pool(self.relu(self.conv2(m1)))
            flat = m2.view(m2.size(0), -1)
            logits = self.fc2(self.relu(self.fc1(flat)))
            return logits, m1, m2

    return RedCNN


def train_cnn(epochs=5, log=print, progress=None):
    """Actividad 4: RedCNN del examen entrenada con MNIST."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    start = time.time()
    ensure_dirs()
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[04] Descargando/preparando MNIST y RedCNN en {device}...")
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    root = str(DIR_DATOS / "MNIST")
    train_set = datasets.MNIST(root, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
    RedCNN = _make_cnn()
    model = RedCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    history = []

    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        correct, total = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            correct += int((logits.argmax(1) == labels).sum().item())
            total += int(labels.size(0))

        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss += float(loss_fn(logits, labels).item())
                val_correct += int((logits.argmax(1) == labels).sum().item())
                val_total += int(labels.size(0))
        row = {
            "epoca": epoch + 1,
            "train_loss": loss_sum / len(train_loader),
            "val_loss": val_loss / len(test_loader),
            "train_acc": correct / total * 100,
            "val_acc": val_correct / val_total * 100,
        }
        history.append(row)
        log(
            f"[04] Época {epoch + 1}/{epochs}: "
            f"loss={row['train_loss']:.4f}, accuracy prueba={row['val_acc']:.2f}%."
        )
        if progress:
            progress(epoch + 1, epochs)

    model.eval()
    cm = np.zeros((10, 10), dtype=int)
    per_digit_total = np.zeros(10, dtype=int)
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            preds = logits.argmax(1).cpu().numpy()
            real = labels.numpy()
            np.add.at(cm, (real, preds), 1)
            np.add.at(per_digit_total, real, 1)
    per_digit_accuracy = [
        float(cm[d, d] / per_digit_total[d] * 100) for d in range(10)
    ]
    image, label = test_set[0]
    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        probs = torch.softmax(logits, 1).cpu().numpy()[0]
    torch.save(model.cpu().state_dict(), DIR_MODELOS / "cnn_logistica.pth")
    result = {
        "ejecutado": True,
        "dispositivo": str(device),
        "epocas": epochs,
        "accuracy": float(cm.trace() / cm.sum() * 100),
        "historial": history,
        "matriz_confusion": cm.tolist(),
        "accuracy_por_digito": per_digit_accuracy,
        "prediccion_prueba_0": {
            "real": int(label),
            "predicho": int(np.argmax(probs)),
            "confianza": float(probs.max() * 100),
        },
        "galeria": [
            {
                "real": int(test_set[i][1]),
                "pixeles": np.clip(
                    test_set[i][0].squeeze().numpy() * 0.3081 + 0.1307, 0, 1
                ).tolist(),
            }
            for i in range(8)
        ],
        "total_parametros": int(sum(p.numel() for p in model.parameters())),
        "tiempo_seg": round(time.time() - start, 2),
    }
    log(f"[04] CNN lista: accuracy prueba={result['accuracy']:.2f}%.")
    return model, result


def load_cnn():
    import torch

    path = DIR_MODELOS / "cnn_logistica.pth"
    if not path.exists():
        return None
    RedCNN = _make_cnn()
    model = RedCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_digit(model, pixels):
    import torch

    arr = np.asarray(pixels, dtype=np.float32)
    if arr.max() > 1:
        arr /= 255.0
    arr = (arr - 0.1307) / 0.3081
    x = torch.from_numpy(arr).reshape(1, 1, 28, 28)
    with torch.no_grad():
        logits, map1, map2 = model.with_maps(x)
        probs = torch.softmax(logits, 1).numpy()[0]

    def maps_as_lists(tensor, n=8):
        result = []
        for layer in tensor.squeeze(0).numpy()[:n]:
            lo, hi = float(layer.min()), float(layer.max())
            normalized = (layer - lo) / (hi - lo) if hi > lo else layer * 0
            result.append(normalized.tolist())
        return result

    return {
        "predicho": int(probs.argmax()),
        "confianza": float(probs.max() * 100),
        "probabilidades": (probs * 100).tolist(),
        "conv1": maps_as_lists(map1),
        "conv2": maps_as_lists(map2),
    }


def verify(df, expected, cnn_result=None, log=print):
    """Actividad 5: invariantes equivalentes a las aserciones del script base."""
    checks = [
        {"nombre": "Cantidad esperada", "regla": f"len(datos) == {expected}", "ok": len(df) == expected},
        {"nombre": "Sin valores nulos", "regla": "nulos == 0", "ok": int(df.isnull().sum().sum()) == 0},
        {"nombre": "Tres clusters", "regla": "nunique(cluster) == 3", "ok": "cluster" in df and df.cluster.nunique() == 3},
        {"nombre": "Objetivo binario", "regla": "retraso ∈ {0,1}", "ok": bool(df.retraso.isin([0, 1]).all())},
    ]
    assert checks[0]["ok"]
    assert checks[1]["ok"]
    assert checks[2]["ok"]
    assert checks[3]["ok"]
    artifacts = []
    for folder in (DIR_DATOS, DIR_MODELOS, DIR_RESULTADOS):
        if folder.exists():
            artifacts.extend(
                {"archivo": str(p.relative_to(ROOT)), "bytes": p.stat().st_size}
                for p in folder.rglob("*")
                if p.is_file()
            )
    result = {
        "ok": all(x["ok"] for x in checks),
        "registros": int(len(df)),
        "nulos": int(df.isnull().sum().sum()),
        "clusters": int(df.cluster.nunique()),
        "pruebas": checks,
        "artefactos": artifacts,
        "cnn_ejecutada": bool(cnn_result and cnn_result.get("ejecutado")),
    }
    log("[05] Las cuatro validaciones aprobaron.")
    return result


def run_pipeline(total=1_000_000, train_digit_model=True, epochs=5, log=print, progress=None):
    """Coordina las cinco actividades y guarda un resumen JSON local."""
    start = time.time()
    if progress:
        progress(2, "Generación de datos")
    df, data_result = generate_data(total, log)
    if progress:
        progress(22, "Random Forest")
    _, rf_result = train_random_forest(df, log)
    if progress:
        progress(48, "K-Means y PCA")
    _, _, km_result = train_kmeans(df, log)
    cnn_result = {"ejecutado": False}
    if train_digit_model:
        if progress:
            progress(65, "CNN / MNIST")

        def epoch_progress(ep, count):
            if progress:
                progress(65 + int(ep / count * 27), f"CNN · época {ep}/{count}")

        _, cnn_result = train_cnn(epochs, log, epoch_progress)
    else:
        log("[04] CNN omitida según la configuración.")
    if progress:
        progress(95, "Verificación")
    verify_result = verify(df, total, cnn_result, log)
    summary = {
        "datos": data_result,
        "random_forest": rf_result,
        "kmeans": km_result,
        "cnn": cnn_result,
        "verificacion": verify_result,
        "meta": {
            "total_envios": total,
            "ejecutar_cnn": bool(train_digit_model),
            "epocas_cnn": epochs,
            "tiempo_total_seg": round(time.time() - start, 2),
        },
    }
    # The dashboard summary stores only sampled chart rows, never the full DataFrame.
    ensure_dirs()
    RUTA_ESTADO.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    if progress:
        progress(100, "Completado")
    log(f"Pipeline terminado en {summary['meta']['tiempo_total_seg']} s.")
    return summary


def load_state():
    if RUTA_ESTADO.exists():
        try:
            return json.loads(RUTA_ESTADO.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def predict_shipment(values):
    """Predicción para los cinco sliders del simulador."""
    rf_path = DIR_MODELOS / "random_forest.joblib"
    km_path = DIR_MODELOS / "kmeans.joblib"
    scaler_path = DIR_MODELOS / "escalador.joblib"
    if not (rf_path.exists() and km_path.exists() and scaler_path.exists()):
        raise FileNotFoundError("Ejecuta primero las actividades de entrenamiento.")
    frame = pd.DataFrame([values], columns=FEATURES)
    rf = joblib.load(rf_path)
    km = joblib.load(km_path)
    scaler = joblib.load(scaler_path)
    prediction = int(rf.predict(frame)[0])
    probability = float(rf.predict_proba(frame)[0, 1])
    votes = [int(tree.predict(frame.to_numpy())[0]) for tree in rf.estimators_]
    cluster_id = int(km.predict(scaler.transform(frame))[0])
    _, theoretical = risk_probability(**values)
    return {
        "prediccion": prediction,
        "etiqueta": "Retrasado" if prediction else "A tiempo",
        "probabilidad": probability * 100,
        "votos_retraso": int(sum(votes)),
        "votos_a_tiempo": int(len(votes) - sum(votes)),
        "cluster": cluster_id,
        "probabilidad_teorica": float(theoretical) * 100,
    }
