# RUTA / 42 — Ariel

Aplicación de escritorio Tkinter con una consola lateral oscura y acentos mandarina. Mantiene el pipeline de cinco actividades: generación sintética, Random Forest, K-Means, CNN/MNIST y verificación. Incluye exploración estadística, vista 2D/3D, árbol real del ensamble, predicción de envío y dibujo de dígitos.

```powershell
cd Ariel
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

El entrenamiento se inicia manualmente desde la parte superior. Para probar rápidamente, selecciona 10,000 envíos y desactiva CNN. Los CSV, pesos, caché MNIST y estado se escriben únicamente dentro de esta carpeta.
