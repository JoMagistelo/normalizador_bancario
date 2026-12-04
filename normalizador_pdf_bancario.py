"""Normalizador PDF Bancario v2.0: escala, giro y exclusion por pagina.

Uso: py normalizador_pdf_bancario.py
Dependencias: PyMuPDF, Pillow. OpenCV opcional para Autoalinear.

No modifica los archivos originales ni envia datos a servicios externos.
"""
from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

try:
    import fitz
    from PIL import Image, ImageTk
except ImportError as exc:
    raise SystemExit(
        "Faltan dependencias. Ejecuta: py -m pip install pymupdf pillow opencv-python"
    ) from exc

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

DPI_PREVIEW = 105
DPI_MATCH = 145
MM_TO_PT = 72 / 25.4


def render_image(page, dpi: int = DPI_PREVIEW) -> Image.Image:
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def adjust_image(img: Image.Image, width: int, height: int,
                 scale_x: float, scale_y: float, dx_mm: float, dy_mm: float,
                 dpi: int = DPI_PREVIEW) -> Image.Image:
    """Escala y desplaza el contenido, sin variar el lienzo de salida."""
    sx, sy = scale_x / 100, scale_y / 100
    dx = dx_mm * dpi / 25.4
    dy = dy_mm * dpi / 25.4
    return img.transform(
        (width, height), Image.Transform.AFFINE,
        (1 / sx, 0, -dx / sx, 0, 1 / sy, -dy / sy),
        resample=Image.Resampling.BICUBIC, fillcolor="white",
    )


def estimate_alignment(ref_page, scan_page):
    """Registra elementos comunes: SIFT + RANSAC, sin depender del titular."""
    if cv2 is None or not hasattr(cv2, "SIFT_create"):
        raise ValueError("Para alineacion automatica instala OpenCV: py -m pip install opencv-python")

    ref = np.asarray(render_image(ref_page, DPI_MATCH).convert("L"))
    scn = np.asarray(render_image(scan_page, DPI_MATCH).convert("L"))

    sift = cv2.SIFT_create(nfeatures=2400, contrastThreshold=0.022)
    # Se prioriza el 85% superior: las ultimas tablas pueden cambiar entre cuentas.
    mask_ref = np.zeros(ref.shape, dtype=np.uint8)
    mask_scn = np.zeros(scn.shape, dtype=np.uint8)
    mask_ref[:int(ref.shape[0] * .85), :] = 255
    mask_scn[:int(scn.shape[0] * .85), :] = 255
    kp_r, des_r = sift.detectAndCompute(ref, mask_ref)
    kp_s, des_s = sift.detectAndCompute(scn, mask_scn)
    if des_r is None or des_s is None or len(kp_r) < 8 or len(kp_s) < 8:
        raise ValueError("No hay suficientes puntos visuales comunes; utiliza los controles manuales.")

    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = bf.knnMatch(des_s, des_r, k=2)
    good = [a for a, b in pairs if a.distance < .73 * b.distance]
    if len(good) < 7:
        raise ValueError(
            f"Solo encontre {len(good)} coincidencias fiables. Prueba con otro PDF "
            "digital del mismo formato o ajusta manualmente."
        )
    src = np.float32([kp_s[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.5,
        maxIters=12000, confidence=.997,
    )
    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if matrix is None or n_inliers < 6:
        raise ValueError(
            f"Coincidencias inconsistentes ({n_inliers} validas). Usa ajuste manual."
        )
    a, b, tx = matrix[0]
    c, d, ty = matrix[1]
    scale = math.sqrt(a*a + c*c)
    angle = math.degrees(math.atan2(c, a))
    if not 0.80 <= scale <= 1.90 or abs(angle) > 3:
        raise ValueError(
            f"Registro no fiable: escala {scale*100:.1f}%, giro {angle:.2f} grados. "
            "Prueba el ajuste manual."
        )
    # La exportacion conserva contenido PDF y capa OCR. No rota un scan torcido.
    dx_mm = tx * 25.4 / DPI_MATCH
    dy_mm = ty * 25.4 / DPI_MATCH
    return scale * 100, dx_mm, dy_mm, n_inliers, angle


def preview_scan_coefficients(step_x, step_y, scroll_x, scroll_y,
                              scan_width, scan_height, dpi, values):
    """Mapea los pixeles de pantalla a los del escaneo (inversa afín).

    Replica exactamente la escala, posicion y rotacion aplicada por
    show_pdf_page. Angulo positivo = giro visual antihorario en pantalla.
    """
    sx_pct, sy_pct, dx_mm, dy_mm, angle = values
    sx, sy = sx_pct / 100.0, sy_pct / 100.0
    theta = math.radians(-angle)  # PDF y pixeles tienen ejes Y opuestos
    co, si = math.cos(theta), math.sin(theta)
    cx, cy = scan_width / 2.0, scan_height / 2.0
    dest_x = dx_mm * dpi / 25.4 + sx * cx
    dest_y = dy_mm * dpi / 25.4 + sy * cy
    # Coordenadas del PDF en la zona visible del panel:
    # x_page = (scroll_x + x_pantalla) / step_x
    # y_page = (scroll_y + y_pantalla) / step_y
    ax, by = co / sx, si / sy
    dx, ey = -si / sx, co / sy
    return (
        ax / step_x, by / step_y,
        cx - ax * dest_x - by * dest_y + ax * scroll_x / step_x + by * scroll_y / step_y,
        dx / step_x, ey / step_y,
        cy - dx * dest_x - ey * dest_y + dx * scroll_x / step_x + ey * scroll_y / step_y,
    )


def calculate_excluded_pages(page_count, deleted_pages, delete_from_page=None):
    """Combina exclusiones individuales y corte inclusivo de paginas finales.

    delete_from_page es indice cero basado; None indica que no hay corte.
    No altera el PDF ni el conjunto original de exclusiones individuales.
    """
    excluded = {int(i) for i in deleted_pages if 0 <= int(i) < page_count}
    if delete_from_page is not None:
        start = int(delete_from_page)
        if 0 <= start < page_count:
            excluded.update(range(start, page_count))
    return excluded


def export_pdf(scan_doc, ref_doc, params, filename: str, *,
               per_page=False, page_params=None, excluded_pages=None,
               reference_pages=None):
    """Exporta los PDF sin rasterizar ni perder la capa de texto/OCR.

    Modo v0.0: Portada/Resto para el documento completo.
    Modo v1.0: escala, desplazamiento y giro independiente para cada hoja.
    excluded_pages contiene indices base cero del escaneado que se omiten.
    Modo v2.0: tambien admite corte inclusivo desde cualquier pagina.
    """
    excluded_pages = set(excluded_pages or ())
    page_params = page_params or {}
    reference_pages = reference_pages or {}
    if scan_doc.page_count <= len(excluded_pages):
        raise ValueError("No puedes exportar un PDF sin paginas. Desmarca alguna pagina.")

    output = fitz.open()
    try:
        for i in range(scan_doc.page_count):
            if i in excluded_pages:
                continue
            src = scan_doc[i]
            group = "Portada" if i == 0 else "Resto"
            if per_page:
                values = page_params.get(i, params[group] + [0.0])
                ref_no = reference_pages.get(i, min(i, ref_doc.page_count - 1))
                ref_no = max(0, min(int(ref_no), ref_doc.page_count - 1))
            else:
                values = params[group] + [0.0]
                # Mantiene el comportamiento anterior de referencia 1 / 2.
                ref_no = 0 if i == 0 else min(1, ref_doc.page_count - 1)
            ref = ref_doc[ref_no]
            sx_pct, sy_pct, dx_mm, dy_mm, angle = map(float, values)
            sx, sy = sx_pct / 100.0, sy_pct / 100.0
            if not (0.05 <= sx <= 10 and 0.05 <= sy <= 10):
                raise ValueError(f"Escala no valida en la pagina {i+1}.")
            if not all(map(math.isfinite, (sx, sy, dx_mm, dy_mm, angle))):
                raise ValueError(f"Parametros no validos en la pagina {i+1}.")
            dx, dy = dx_mm * MM_TO_PT, dy_mm * MM_TO_PT
            page = output.new_page(width=ref.rect.width, height=ref.rect.height)
            # Show_pdf_page gira la fuente alrededor de su centro. Para evitar
            # que el contenido se comprima al girar, ampliamos el rectangulo de
            # destino al bounding box correspondiente al angulo exacto.
            radians = math.radians(angle)
            co, si = abs(math.cos(radians)), abs(math.sin(radians))
            w, h = src.rect.width, src.rect.height
            bw = (co * w + si * h) * sx
            bh = (si * w + co * h) * sy
            mx = dx + w * sx / 2
            my = dy + h * sy / 2
            destination = fitz.Rect(mx - bw / 2, my - bh / 2,
                                    mx + bw / 2, my + bh / 2)
            # Transforma todo el contenido PDF (tambien OCR existente).
            # keep_proportion=False conserva la escala independiente X/Y.
            if src.rotation:
                # PyMuPDF show_pdf_page does not reproduce a source page's
                # /Rotate metadata in the same coordinates as get_pixmap.
                # Bake it into a temporary page so preview and export agree.
                with fitz.open() as upright:
                    upright.insert_pdf(scan_doc, from_page=i, to_page=i)
                    upright[0].remove_rotation()
                    page.show_pdf_page(destination, upright, 0,
                                       keep_proportion=False, rotate=angle)
            else:
                page.show_pdf_page(destination, scan_doc, i,
                                   keep_proportion=False, rotate=angle)
        output.set_metadata({
            "title": "PDF escaneado alineado con referencia digital",
            "creator": "Normalizador PDF Bancario v2.0 (local)",
            "subject": "Escala, giro y exclusion por pagina sin rasterizado",
        })
        output.save(filename, garbage=4, deflate=True)
    finally:
        output.close()


class App:
    def __init__(self, root):
        self.root = root
        root.title("Normalizador PDF bancario v2.0 - escala y alineacion")
        root.geometry("1180x890")
        root.minsize(870, 680)
        self.ref_doc = None
        self.scan_doc = None
        self.ref_filename = None
        self.scan_filename = None
        self.group = "Portada"
        self.params = {"Portada": [100., 100., 0., 0.], "Resto": [100., 100., 0., 0.]}
        self.touched_rest = False
        # v1.0: los parametros por pagina solo se usan si el modo esta activado.
        # Claves: indices del PDF escaneado comenzando por cero.
        self.per_page_var = tk.BooleanVar(value=False)
        self.page_params = {}
        self.deleted_pages = set()
        # Un solo punto de corte inclusivo: pagina seleccionada y posteriores.
        # Las exclusiones individuales se conservan por separado.
        self.delete_from_page = None
        self.reference_pages = {}
        self.active_scan_page = 0
        self.delete_page_var = tk.BooleanVar(value=False)
        self.delete_from_var = tk.BooleanVar(value=False)
        self.page_status = tk.StringVar(value="Pagina 1")
        self.rotation_var = tk.StringVar(value="0.0")
        self.rotation_slider_var = tk.DoubleVar(value=0.0)
        self.render_cache = {}
        self.preview_after = None
        self.preview_refs = []
        self._loading_controls = False
        # El zoom solo afecta a la vista previa de superposicion, NUNCA al PDF.
        self.zoom_var = tk.IntVar(value=100)
        self.zoom_text = tk.StringVar(value="100%")
        self.zoom_cache = {}
        self.overlay_after = None
        self.overlay_image_id = None
        self.overlay_photo = None
        self.overlay_page_width = 0.0
        self.overlay_page_height = 0.0
        self.overlay_origin_x = 0.0
        self.overlay_origin_y = 0.0
        self.overlay_fit = 1.0
        self.zoom_pointer_anchor = None

        main = ttk.Frame(root, padding=12)
        main.pack(fill="both", expand=True)
        filebar = ttk.Frame(main)
        filebar.pack(fill="x")
        ttk.Button(filebar, text="1. Abrir PDF DIGITAL", command=self.open_ref).pack(side="left")
        self.ref_label = ttk.Label(filebar, text="Sin referencia", width=34)
        self.ref_label.pack(side="left", padx=(8, 22))
        ttk.Button(filebar, text="2. Abrir PDF ESCANEADO", command=self.open_scan).pack(side="left")
        self.scan_label = ttk.Label(filebar, text="Sin escaneado", width=34)
        self.scan_label.pack(side="left", padx=8)

        # v2.0: boton visible arriba, no oculto bajo las vistas al maximizar
        # o en pantallas cuya escala de Windows aumenta las dimensiones UI.
        actions = ttk.Frame(main)
        actions.pack(fill="x", pady=(9, 2))
        self.status = tk.StringVar(value="Abre ambos PDF. No se alteran los originales.")
        self.root.style_export = ttk.Style(self.root)
        self.root.style_export.configure("ExportarPDF.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 9))
        self.export_button = ttk.Button(
            actions, text="3. EXPORTAR PDF AJUSTADO", command=self.save_result,
            style="ExportarPDF.TButton")
        self.export_button.pack(side="right", padx=(12, 0))
        ttk.Label(actions, textvariable=self.status, wraplength=720).pack(side="left", fill="x", expand=True)

        groupbar = ttk.Frame(main)
        groupbar.pack(fill="x", pady=(12, 5))
        ttk.Label(groupbar, text="Configuracion para:").pack(side="left")
        self.group_var = tk.StringVar(value="Portada")
        group_combo = ttk.Combobox(groupbar, textvariable=self.group_var,
                                   values=("Portada", "Resto"), state="readonly", width=10)
        group_combo.pack(side="left", padx=7)
        self.group_combo = group_combo
        group_combo.bind("<<ComboboxSelected>>", self.change_group)
        ttk.Label(groupbar, text="Pagina digital:").pack(side="left", padx=(16, 4))
        self.ref_page_var = tk.IntVar(value=1)
        self.ref_spin = tk.Spinbox(groupbar, from_=1, to=1, textvariable=self.ref_page_var,
                                   width=5, command=self.on_ref_page_changed)
        self.ref_spin.pack(side="left")
        ttk.Label(groupbar, text="Pagina escaneada:").pack(side="left", padx=(16, 4))
        self.scan_page_var = tk.IntVar(value=1)
        self.scan_spin = tk.Spinbox(groupbar, from_=1, to=1, textvariable=self.scan_page_var,
                                    width=5, command=self.on_scan_page_changed)
        self.scan_spin.pack(side="left")
        self.ref_spin.bind("<KeyRelease>", self.on_ref_page_changed)
        self.scan_spin.bind("<KeyRelease>", self.on_scan_page_changed)
        self.ref_spin.bind("<FocusOut>", self.on_ref_page_changed)
        self.scan_spin.bind("<FocusOut>", self.on_scan_page_changed)
        ttk.Button(groupbar, text="Autoalinear", command=self.auto_align).pack(side="right")

        # Unicamente v1.0: modo individual y eliminacion en la exportacion.
        modebar = ttk.Frame(main)
        modebar.pack(fill="x", pady=(3, 3))
        ttk.Checkbutton(modebar, text="Escalado por pagina", variable=self.per_page_var,
                        command=self.toggle_per_page).pack(side="left", padx=(0, 15))
        ttk.Checkbutton(modebar, text="Eliminar pagina (no exportar)",
                        variable=self.delete_page_var,
                        command=self.toggle_delete_page).pack(side="left", padx=(0, 10))
        self.delete_from_checkbox = ttk.Checkbutton(
            modebar, text="Eliminar todas las paginas a partir de esta",
            variable=self.delete_from_var, command=self.toggle_delete_from_page)
        self.delete_from_checkbox.pack(side="left")
        ttk.Label(modebar, textvariable=self.page_status).pack(side="left", padx=12)
        ttk.Button(modebar, text="Siguiente >", command=lambda: self.go_to_page(+1)).pack(side="right")
        ttk.Button(modebar, text="< Anterior", command=lambda: self.go_to_page(-1)).pack(side="right", padx=6)

        adjustments = ttk.LabelFrame(main, text="Escala del contenido y desplazamiento (no de la hoja)", padding=(10, 6))
        adjustments.pack(fill="x", pady=(6, 10))
        self.vars = [tk.DoubleVar(value=v) for v in self.params[self.group]]
        captions = ["Ancho (%)", "Alto (%)", "Mover X (mm)", "Mover Y (mm)"]
        ranges = [(75, 190), (75, 190), (-80, 80), (-100, 100)]
        self.scales = []
        for i in range(4):
            row = ttk.Frame(adjustments)
            row.grid(row=i, column=0, sticky="ew", padx=6, pady=2)
            ttk.Label(row, text=captions[i], width=16).pack(side="left")
            slider = tk.Scale(row, from_=ranges[i][0], to=ranges[i][1], orient="horizontal",
                              resolution=.2, length=405, variable=self.vars[i], showvalue=True,
                              command=lambda _value, j=i: self.on_sliders(j))
            slider.pack(side="left", fill="x", expand=True)
            self.scales.append(slider)
        # Giro fino con deslizador y giro libre con valor numerico (hasta 180).
        rotation_row = ttk.Frame(adjustments)
        rotation_row.grid(row=4, column=0, sticky="ew", padx=6, pady=(3, 5))
        ttk.Label(rotation_row, text="Rotacion (grados)", width=16).pack(side="left")
        self.rotation_slider = tk.Scale(rotation_row, from_=-10, to=10,
                    resolution=.1, length=310, variable=self.rotation_slider_var,
                    command=self.on_rotation_slider,
                    showvalue=False, orient="horizontal")
        self.rotation_slider.pack(side="left", fill="x", expand=True)
        self.rotation_spin = ttk.Spinbox(rotation_row, from_=-180, to=180,
                       increment=.1, textvariable=self.rotation_var, width=8)
        self.rotation_spin.pack(side="left", padx=(8, 3))
        ttk.Label(rotation_row, text="grados").pack(side="left")
        self.rotation_var.trace_add("write", self.on_rotation_changed)
        self.rotation_spin.bind("<FocusOut>", self.normalize_rotation_input)
        self.rotation_spin.bind("<Return>", self.normalize_rotation_input)
        self.rotation_slider.configure(state="disabled")
        self.rotation_spin.configure(state="disabled")
        adjustments.columnconfigure(0, weight=1)
        self.lock_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(adjustments, text="Mantener proporcion X/Y", variable=self.lock_var).grid(row=0, column=1, sticky="w", padx=17)
        self.overlay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(adjustments, text="Superponer con digital (derecha)", variable=self.overlay_var,
                        command=self.schedule_preview).grid(row=1, column=1, sticky="w", padx=17)
        self.reset_button = ttk.Button(adjustments, text="Restablecer esta seccion",
                                       command=self.reset_group)
        self.reset_button.grid(row=2, column=1, sticky="w", padx=17)
        ttk.Label(adjustments, text="Consejo: aproxima las lineas y encabezados.\n"
                                   "Los textos personales cambiaran entre estados.",
                  foreground="#666").grid(row=3, column=1, sticky="w", padx=17)

        images_frame = ttk.Frame(main)
        images_frame.pack(fill="both", expand=True)
        side_a = ttk.LabelFrame(images_frame, text="DIGITAL: plantilla", padding=5)
        side_b = ttk.LabelFrame(images_frame, text="ESCANEADO ajustado / superposicion", padding=5)
        side_a.pack(side="left", fill="both", expand=True, padx=(0, 5))
        side_b.pack(side="left", fill="both", expand=True, padx=(5, 0))
        self.preview_a = ttk.Label(side_a, text="Abre el PDF digital", anchor="center")
        self.preview_a.pack(fill="both", expand=True)
        self.preview_a.bind("<Configure>", self.schedule_preview)

        # Unicamente sustituye la imagen fija de la derecha por una vista con
        # zoom, desplazamiento y scroll. El escalado/exportacion no cambian.
        zoom_bar = ttk.Frame(side_b)
        zoom_bar.pack(fill="x", pady=(0, 5))
        ttk.Label(zoom_bar, text="Zoom:").pack(side="left")
        ttk.Button(zoom_bar, text="-", width=3,
                   command=lambda: self.zoom_step(-25)).pack(side="left", padx=(6, 0))
        self.zoom_slider = tk.Scale(zoom_bar, from_=100, to=800, resolution=25,
                                    length=145, variable=self.zoom_var, showvalue=False,
                                    orient="horizontal", command=self.on_zoom_changed)
        self.zoom_slider.pack(side="left", padx=3)
        ttk.Button(zoom_bar, text="+", width=3,
                   command=lambda: self.zoom_step(25)).pack(side="left")
        ttk.Label(zoom_bar, textvariable=self.zoom_text, width=6).pack(side="left", padx=(6, 0))
        ttk.Button(zoom_bar, text="Ajustar", command=lambda: self.zoom_set(100)).pack(side="right")

        overlay_frame = ttk.Frame(side_b)
        overlay_frame.pack(fill="both", expand=True)
        self.zoom_canvas = tk.Canvas(overlay_frame, background="#777777", highlightthickness=0,
                                     cursor="fleur")
        self.zoom_vbar = ttk.Scrollbar(overlay_frame, orient="vertical", command=self.scroll_overlay_y)
        self.zoom_hbar = ttk.Scrollbar(overlay_frame, orient="horizontal", command=self.scroll_overlay_x)
        self.zoom_canvas.configure(xscrollcommand=self.zoom_hbar.set,
                                   yscrollcommand=self.zoom_vbar.set)
        self.zoom_canvas.grid(row=0, column=0, sticky="nsew")
        self.zoom_vbar.grid(row=0, column=1, sticky="ns")
        self.zoom_hbar.grid(row=1, column=0, sticky="ew")
        overlay_frame.rowconfigure(0, weight=1)
        overlay_frame.columnconfigure(0, weight=1)
        self.zoom_canvas.bind("<Configure>", self.on_overlay_resize)
        self.zoom_canvas.bind("<ButtonPress-1>", self.on_overlay_drag_start)
        self.zoom_canvas.bind("<B1-Motion>", self.on_overlay_drag)
        self.zoom_canvas.bind("<MouseWheel>", self.on_overlay_wheel)
        self.zoom_canvas.bind("<Shift-MouseWheel>", self.on_overlay_wheel_horizontal)
        self.zoom_canvas.bind("<Control-MouseWheel>", self.on_overlay_wheel_zoom)
        self.zoom_canvas.bind("<Button-4>", lambda _e: self.on_linux_wheel(-1))
        self.zoom_canvas.bind("<Button-5>", lambda _e: self.on_linux_wheel(1))

        # La exportacion ahora esta anclada en la parte superior: este panel
        # puede crecer sin ocultar el boton en pantallas de menor altura.
        root.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        for doc in (self.ref_doc, self.scan_doc):
            if doc is not None:
                doc.close()
        self.root.destroy()

    def open_ref(self):
        file = filedialog.askopenfilename(title="PDF digital de referencia", filetypes=[("PDF", "*.pdf")])
        if not file:
            return
        self.open_document(file, is_ref=True)

    def open_scan(self):
        file = filedialog.askopenfilename(title="PDF escaneado que deseas ajustar", filetypes=[("PDF", "*.pdf")])
        if not file:
            return
        self.open_document(file, is_ref=False)

    def open_document(self, path, is_ref):
        try:
            new_doc = fitz.open(path)
            if new_doc.page_count == 0:
                raise ValueError("El PDF no contiene paginas")
            if new_doc.needs_pass:
                raise ValueError("Este PDF requiere una contrasena; abre una copia desbloqueada")
        except Exception as exc:
            messagebox.showerror("No se pudo abrir", str(exc))
            return
        self._loading_controls = True
        if is_ref:
            if self.ref_doc is not None:
                self.ref_doc.close()
            self.ref_doc = new_doc
            self.ref_filename = path
            self.ref_label.configure(text=Path(path).name[:35])
            self.ref_spin.configure(to=new_doc.page_count)
            self.reference_pages = {i: min(n, new_doc.page_count - 1)
                                    for i, n in self.reference_pages.items()}
        else:
            if self.scan_doc is not None:
                self.scan_doc.close()
            self.scan_doc = new_doc
            self.scan_filename = path
            self.scan_label.configure(text=Path(path).name[:35])
            self.scan_spin.configure(to=new_doc.page_count)
            # No reutilizar parametros ni paginas marcadas de otro documento.
            self.page_params.clear()
            self.deleted_pages.clear()
            self.delete_from_page = None
            self.reference_pages.clear()
            self.active_scan_page = 0
        self.render_cache.clear()
        self.zoom_cache.clear()
        self.ref_page_var.set(1)
        self.scan_page_var.set(1)
        self.active_scan_page = 0
        self._loading_controls = False
        self.load_active_controls()
        self.sync_overlay_geometry()
        self.status.set(f"Digital: {self.ref_doc.page_count if self.ref_doc else '-'} paginas | "
                        f"Escaneado: {self.scan_doc.page_count if self.scan_doc else '-'} paginas.")
        self.schedule_preview()

    def change_group(self, _event=None):
        if self.per_page_var.get():
            return
        self.store_params()
        self.group = self.group_var.get()
        if self.group == "Resto":
            self.touched_rest = True
        self._loading_controls = True
        try:
            for var, val in zip(self.vars, self.params[self.group]):
                var.set(val)
            pg = 1 if self.group == "Portada" else 2
            self.scan_page_var.set(min(pg, self.scan_doc.page_count) if self.scan_doc else pg)
            self.ref_page_var.set(min(pg, self.ref_doc.page_count) if self.ref_doc else pg)
        finally:
            self._loading_controls = False
        self.active_scan_page = (self.page_index(self.scan_doc, self.scan_page_var)
                                 if self.scan_doc else 0)
        self.load_active_controls()
        self.sync_overlay_geometry()
        self.schedule_preview()

    def store_params(self):
        values = [v.get() for v in self.vars]
        if self.per_page_var.get():
            idx = self.active_scan_page
            previous = self.page_params.get(idx, values + [0.0])
            try:
                angle = float(self.rotation_var.get())
                if not math.isfinite(angle) or abs(angle) > 180:
                    angle = previous[4]
            except (ValueError, tk.TclError):
                angle = previous[4]
            self.page_params[idx] = values + [angle]
        else:
            self.params[self.group] = values
            if self.group == "Portada" and not self.touched_rest:
                self.params["Resto"] = self.params["Portada"].copy()

    def defaults_for_page(self, index):
        group = "Portada" if index == 0 else "Resto"
        return self.params[group].copy() + [0.0]

    def load_active_controls(self):
        """Muestra los ajustes guardados de ESTA pagina sin tocar las demas."""
        self._loading_controls = True
        try:
            idx = self.active_scan_page
            if self.per_page_var.get():
                vals = self.page_params.setdefault(idx, self.defaults_for_page(idx))
            else:
                vals = self.params[self.group] + [0.0]
            for var, val in zip(self.vars, vals[:4]):
                var.set(val)
            self.rotation_var.set(f"{vals[4]:.2f}")
            self.rotation_slider_var.set(max(-10.0, min(10.0, vals[4])))
            self.delete_page_var.set(idx in self.deleted_pages)
            self.delete_from_var.set(idx == self.delete_from_page)
            count = self.scan_doc.page_count if self.scan_doc else 0
            if self.delete_from_page is not None and idx >= self.delete_from_page:
                suffix = f" | OMITIR (desde pagina {self.delete_from_page+1})"
            elif idx in self.deleted_pages:
                suffix = " | OMITIR AL EXPORTAR"
            else:
                suffix = ""
            self.page_status.set(f"Pagina {idx+1}/{count or '-'}{suffix}")
        finally:
            self._loading_controls = False

    def toggle_per_page(self):
        if self.per_page_var.get():
            # En el primer cambio a modo individual heredamos ajustes anteriores
            # de Portada/Resto para que ninguna pagina salte de posicion.
            if not self.page_params:
                self.params[self.group] = [v.get() for v in self.vars]
                if self.group == "Portada" and not self.touched_rest:
                    self.params["Resto"] = self.params["Portada"].copy()
                if self.scan_doc:
                    self.page_params = {i: self.defaults_for_page(i)
                                        for i in range(self.scan_doc.page_count)}
            self.group_combo.configure(state="disabled")
            self.rotation_slider.configure(state="normal")
            self.rotation_spin.configure(state="normal")
            self.reset_button.configure(text="Restablecer esta pagina")
        else:
            # Los cambios individuales ya se conservaron a medida que se editaron.
            self.group_combo.configure(state="readonly")
            self.rotation_slider.configure(state="disabled")
            self.rotation_spin.configure(state="disabled")
            self.reset_button.configure(text="Restablecer esta seccion")
        self.active_scan_page = self.page_index(self.scan_doc, self.scan_page_var) if self.scan_doc else 0
        self.load_active_controls()
        self.schedule_preview()


    def on_scan_page_changed(self, _event=None):
        if self._loading_controls:
            return
        if self.scan_doc is None:
            return
        new_index = self.page_index(self.scan_doc, self.scan_page_var)
        if new_index != self.active_scan_page:
            self.store_params()  # el indice activo aun corresponde a la anterior
            if self.per_page_var.get():
                if self.ref_doc:
                    # Cada pagina recuerda tambien su pagina digital de referencia.
                    if self.active_scan_page not in self.reference_pages:
                        self.reference_pages[self.active_scan_page] = self.page_index(
                            self.ref_doc, self.ref_page_var)
                    self._loading_controls = True
                    try:
                        ref_index = self.reference_pages.setdefault(
                            new_index, min(new_index, self.ref_doc.page_count - 1))
                        self.ref_page_var.set(ref_index + 1)
                    finally:
                        self._loading_controls = False
            self.active_scan_page = new_index
            self.load_active_controls()
            self.sync_overlay_geometry()
        self.schedule_preview()

    def on_ref_page_changed(self, _event=None):
        if self._loading_controls:
            return
        if self.ref_doc and self.per_page_var.get():
            self.reference_pages[self.active_scan_page] = self.page_index(
                self.ref_doc, self.ref_page_var)
        self.sync_overlay_geometry()
        self.schedule_preview()

    def go_to_page(self, step):
        if not self.scan_doc:
            return
        index = self.page_index(self.scan_doc, self.scan_page_var)
        to = max(0, min(index + step, self.scan_doc.page_count - 1))
        self.scan_page_var.set(to + 1)
        self.on_scan_page_changed()

    def excluded_pages_for_export(self):
        if not self.scan_doc:
            return set()
        return calculate_excluded_pages(
            self.scan_doc.page_count, self.deleted_pages, self.delete_from_page)

    def update_exclusion_status(self):
        if not self.scan_doc:
            return
        excluded = self.excluded_pages_for_export()
        keep = self.scan_doc.page_count - len(excluded)
        if self.delete_from_page is not None:
            reason = f" | Corte desde pagina {self.delete_from_page+1}"
        else:
            reason = ""
        self.status.set(
            f"Exportacion: {keep} pagina(s) conservada(s), "
            f"{len(excluded)} omitida(s){reason}. El PDF original no cambia.")

    def toggle_delete_page(self):
        if self.scan_doc is None:
            self.delete_page_var.set(False)
            return
        idx = self.page_index(self.scan_doc, self.scan_page_var)
        if self.delete_page_var.get():
            self.deleted_pages.add(idx)
        else:
            self.deleted_pages.discard(idx)
        self.load_active_controls()
        self.update_exclusion_status()

    def toggle_delete_from_page(self):
        """Marca/desmarca el punto de inicio de eliminacion del resto del PDF.

        Marcar una pagina nueva mueve el corte, no acumula cortes. Desmarcar
        la pagina inicial retira el corte, manteniendo marcas individuales.
        """
        if self.scan_doc is None:
            self.delete_from_var.set(False)
            return
        idx = self.page_index(self.scan_doc, self.scan_page_var)
        if self.delete_from_var.get():
            self.delete_from_page = idx
        elif self.delete_from_page == idx:
            self.delete_from_page = None
        self.load_active_controls()
        self.update_exclusion_status()

    def on_rotation_slider(self, value):
        if self._loading_controls or not self.per_page_var.get():
            return
        self.rotation_var.set(f"{float(value):.1f}")

    def on_rotation_changed(self, *_args):
        if self._loading_controls or not self.per_page_var.get():
            return
        try:
            value = float(self.rotation_var.get())
            if math.isfinite(value) and abs(value) <= 180:
                self.rotation_slider_var.set(max(-10, min(10, value)))
        except ValueError:
            return  # Permitir entrada temporal vacia al escribir.
        self.store_params()
        self.schedule_preview()

    def normalize_rotation_input(self, _event=None):
        if not self.per_page_var.get():
            return
        try:
            value = float(self.rotation_var.get())
            if not math.isfinite(value) or abs(value) > 180:
                raise ValueError
        except ValueError:
            value = self.page_params.get(self.active_scan_page,
                                         self.defaults_for_page(self.active_scan_page))[4]
        self.rotation_var.set(f"{value:.2f}")

    def on_sliders(self, index):
        if self._loading_controls:
            return
        if index == 0 and self.lock_var.get():
            self.vars[1].set(self.vars[0].get())
        elif index == 1 and self.lock_var.get():
            self.vars[0].set(self.vars[1].get())
        self.store_params()
        self.schedule_preview()

    def reset_group(self):
        self._loading_controls = True
        try:
            for v, n in zip(self.vars, (100, 100, 0, 0)):
                v.set(n)
        finally:
            self._loading_controls = False
        if self.per_page_var.get():
            self.rotation_var.set(0.0)
        self.store_params()
        self.schedule_preview()

    def page_index(self, doc, var):
        try:
            return max(0, min(int(var.get()) - 1, doc.page_count - 1))
        except (ValueError, tk.TclError):
            return 0

    def render_cached(self, doc, index, doc_key):
        key = (doc_key, index)
        if key not in self.render_cache:
            if len(self.render_cache) > 9:
                self.render_cache.clear()
            self.render_cache[key] = render_image(doc[index], DPI_PREVIEW)
        return self.render_cache[key]

    def schedule_preview(self, _event=None):
        if self.preview_after is not None:
            self.root.after_cancel(self.preview_after)
        self.preview_after = self.root.after(180, self.refresh_preview)

    def refresh_preview(self):
        self.preview_after = None
        if not self.ref_doc or not self.scan_doc:
            return
        try:
            idx_ref = self.page_index(self.ref_doc, self.ref_page_var)
            ref = self.render_cached(self.ref_doc, idx_ref, "ref")
            self.update_image(self.preview_a, ref)
            self.refresh_overlay()
        except Exception as exc:
            self.status.set(f"Error en la vista previa: {exc}")

    # -- Zoom visual de la superposicion (derecha) --
    def on_zoom_changed(self, _value=None):
        self.zoom_text.set(f"{self.zoom_var.get()}%")
        self.sync_overlay_geometry(anchor=self.zoom_pointer_anchor)
        self.schedule_overlay()

    def zoom_set(self, value):
        self.zoom_slider.set(max(100, min(800, round(value / 25) * 25)))
        # Aplicar de inmediato conserva el anclaje del cursor con Ctrl+rueda;
        # el callback diferido del slider queda sin efectos adicionales.
        self.on_zoom_changed()

    def zoom_step(self, change):
        self.zoom_set(self.zoom_var.get() + change)

    def on_overlay_resize(self, _event=None):
        self.sync_overlay_geometry()
        self.schedule_overlay()

    def sync_overlay_geometry(self, anchor=None):
        """Preserva el punto observado al cambiar el zoom o el tamano del panel."""
        if not self.ref_doc or not self.scan_doc:
            return
        canvas = self.zoom_canvas
        cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        ax, ay = anchor if anchor is not None else (cw / 2, ch / 2)
        old_w, old_h = self.overlay_page_width, self.overlay_page_height
        if old_w > 0 and old_h > 0:
            relative_x = (canvas.canvasx(ax) - self.overlay_origin_x) / old_w
            relative_y = (canvas.canvasy(ay) - self.overlay_origin_y) / old_h
        else:
            relative_x = relative_y = .5
        idx_ref = self.page_index(self.ref_doc, self.ref_page_var)
        page = self.render_cached(self.ref_doc, idx_ref, "ref")
        self.overlay_fit = min(max(1, cw - 12) / page.width,
                               max(1, ch - 12) / page.height)
        factor = self.overlay_fit * self.zoom_var.get() / 100
        nw, nh = page.width * factor, page.height * factor
        pad_x = max(0.0, (cw - nw) / 2)
        pad_y = max(0.0, (ch - nh) / 2)
        region_w, region_h = max(cw, nw), max(ch, nh)
        self.overlay_page_width, self.overlay_page_height = nw, nh
        self.overlay_origin_x, self.overlay_origin_y = pad_x, pad_y
        canvas.configure(scrollregion=(0, 0, region_w, region_h))
        canvas.xview_moveto(max(0., pad_x + relative_x * nw - ax) / region_w)
        canvas.yview_moveto(max(0., pad_y + relative_y * nh - ay) / region_h)

    def schedule_overlay(self):
        if self.overlay_after is not None:
            self.root.after_cancel(self.overlay_after)
        self.overlay_after = self.root.after(35, self.refresh_overlay)

    def scroll_overlay_x(self, *args):
        self.zoom_canvas.xview(*args)
        self.schedule_overlay()

    def scroll_overlay_y(self, *args):
        self.zoom_canvas.yview(*args)
        self.schedule_overlay()

    def on_overlay_drag_start(self, event):
        self.zoom_canvas.scan_mark(event.x, event.y)

    def on_overlay_drag(self, event):
        self.zoom_canvas.scan_dragto(event.x, event.y, gain=1)
        self.schedule_overlay()

    def on_overlay_wheel(self, event):
        self.zoom_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        self.schedule_overlay()
        return "break"

    def on_overlay_wheel_horizontal(self, event):
        self.zoom_canvas.xview_scroll(-1 if event.delta > 0 else 1, "units")
        self.schedule_overlay()
        return "break"

    def on_linux_wheel(self, direction):
        self.zoom_canvas.yview_scroll(direction, "units")
        self.schedule_overlay()
        return "break"

    def on_overlay_wheel_zoom(self, event):
        self.zoom_pointer_anchor = (event.x, event.y)
        try:
            self.zoom_step(25 if event.delta > 0 else -25)
        finally:
            self.zoom_pointer_anchor = None
        return "break"

    def render_zoom_cached(self, doc, index, doc_key, dpi):
        if dpi == DPI_PREVIEW:
            return self.render_cached(doc, index, doc_key)
        key = (doc_key, index, dpi)
        if key not in self.zoom_cache:
            # Conservar solo la pareja actual para que el zoom no acumule RAM.
            if len(self.zoom_cache) >= 2:
                self.zoom_cache.clear()
            self.zoom_cache[key] = render_image(doc[index], dpi)
        return self.zoom_cache[key]

    def refresh_overlay(self):
        """Renderiza solo la region visible: zoom nitido, sin generar imagenes enormes."""
        if self.overlay_after is not None:
            self.root.after_cancel(self.overlay_after)
            self.overlay_after = None
        if not self.ref_doc or not self.scan_doc:
            return
        if not self.overlay_page_width or not self.overlay_page_height:
            self.sync_overlay_geometry()
        try:
            canvas = self.zoom_canvas
            cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
            # DPI dinamico para que los encabezados y lineas sigan nitidos
            # al acercarse; el PDF exportado sigue siendo el original vectorial.
            needed = DPI_PREVIEW * self.overlay_fit * self.zoom_var.get() / 100
            dpi = max(DPI_PREVIEW, min(300, int(math.ceil(needed * 1.15 / 10) * 10)))
            ir = self.page_index(self.ref_doc, self.ref_page_var)
            is_ = self.page_index(self.scan_doc, self.scan_page_var)
            ref = self.render_zoom_cached(self.ref_doc, ir, "ref", dpi)
            scan = self.render_zoom_cached(self.scan_doc, is_, "scan", dpi)
            # Transformar el recorte visible directamente: no rasterizar toda
            # la pagina a 800% cada vez que se mueve un deslizador.
            step_x = self.overlay_page_width / ref.width
            step_y = self.overlay_page_height / ref.height
            scroll_x = canvas.canvasx(0) - self.overlay_origin_x
            scroll_y = canvas.canvasy(0) - self.overlay_origin_y
            coefficients_ref = (1 / step_x, 0, scroll_x / step_x,
                                0, 1 / step_y, scroll_y / step_y)
            if self.overlay_var.get():
                digital_view = ref.transform((cw, ch), Image.Transform.AFFINE,
                                             coefficients_ref,
                                             resample=Image.Resampling.BICUBIC,
                                             fillcolor="white")
            if self.per_page_var.get():
                values = self.page_params.get(is_, self.defaults_for_page(is_))
            else:
                values = self.params[self.group] + [0.0]
            coefficients_scan = preview_scan_coefficients(
                step_x, step_y, scroll_x, scroll_y,
                scan.width, scan.height, dpi, values)
            scan_view = scan.transform((cw, ch), Image.Transform.AFFINE,
                                       coefficients_scan,
                                       resample=Image.Resampling.BICUBIC,
                                       fillcolor="white")
            final = Image.blend(digital_view, scan_view, .50) if self.overlay_var.get() else scan_view
            self.overlay_photo = ImageTk.PhotoImage(final)
            cx, cy = canvas.canvasx(0), canvas.canvasy(0)
            if self.overlay_image_id is None:
                self.overlay_image_id = canvas.create_image(cx, cy, anchor="nw",
                                                            image=self.overlay_photo)
            else:
                canvas.coords(self.overlay_image_id, cx, cy)
                canvas.itemconfigure(self.overlay_image_id, image=self.overlay_photo)
        except Exception as exc:
            self.status.set(f"Error en la vista de superposicion: {exc}")

    def update_image(self, label, img):
        max_w = max(260, label.winfo_width() - 8)
        max_h = max(330, label.winfo_height() - 8)
        thumb = img.copy()
        thumb.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        tkimg = ImageTk.PhotoImage(thumb)
        label.configure(image=tkimg, text="")
        label.image = tkimg

    def auto_align(self):
        if not self.ref_doc or not self.scan_doc:
            messagebox.showinfo("Faltan PDF", "Abre primero el digital y el escaneado")
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            ir = self.page_index(self.ref_doc, self.ref_page_var)
            is_ = self.page_index(self.scan_doc, self.scan_page_var)
            # For BBVA, match only stable header anchors. Never fall back to
            # the experimental full-page matcher after rejecting a BBVA fit.
            if cv2 is not None:
                from bbva_alignment import reference_anchors, choose_bbva_alignment
                if any(reference_anchors(p) is not None for p in self.ref_doc):
                    result, ref_index = choose_bbva_alignment(
                        self.ref_doc, self.scan_doc[is_], ir)
                    if not self.per_page_var.get():
                        self.per_page_var.set(True)
                        self.toggle_per_page()
                    self._loading_controls = True
                    try:
                        self.active_scan_page = is_
                        self.reference_pages[is_] = ref_index
                        self.ref_page_var.set(ref_index + 1)
                        for var, val in zip(self.vars, result.values[:4]):
                            var.set(round(val, 2))
                        self.rotation_var.set(f"{result.angle:.2f}")
                        self.rotation_slider_var.set(max(-10, min(10, result.angle)))
                    finally:
                        self._loading_controls = False
                    self.store_params()
                    self.sync_overlay_geometry()
                    self.status.set(
                        f"BBVA: {result.inliers} coincidencias | "
                        f"bordes {result.edge_score:.0%} | error mediano "
                        f"{result.residual_pt:.2f} pt | referencia {ref_index+1}. "
                        "Verifica los margenes antes de exportar.")
                    self.schedule_preview()
                    return
            scale, dx, dy, n, angle = estimate_alignment(self.ref_doc[ir], self.scan_doc[is_])
            if not -80 <= dx <= 80 or not -100 <= dy <= 100:
                raise ValueError("El desplazamiento calculado es excesivo y podria indicar una falsa coincidencia")
            self._loading_controls = True
            try:
                for var, val in zip(self.vars, (scale, scale, dx, dy)):
                    var.set(round(val, 2))
            finally:
                self._loading_controls = False
            if self.per_page_var.get():
                # OpenCV usa coordenadas de imagen; show_pdf_page gira en el
                # sentido opuesto. Corrige X/Y por el nuevo centro de giro.
                rad = math.radians(angle)
                cx = self.scan_doc[is_].rect.width * DPI_MATCH / 144
                cy = self.scan_doc[is_].rect.height * DPI_MATCH / 144
                factor = scale / 100
                tx = dx * DPI_MATCH / 25.4
                ty = dy * DPI_MATCH / 25.4
                new_tx = tx - factor * cx + factor * (math.cos(rad)*cx - math.sin(rad)*cy)
                new_ty = ty - factor * cy + factor * (math.sin(rad)*cx + math.cos(rad)*cy)
                self._loading_controls = True
                try:
                    self.vars[2].set(round(new_tx * 25.4 / DPI_MATCH, 2))
                    self.vars[3].set(round(new_ty * 25.4 / DPI_MATCH, 2))
                    self.rotation_var.set(round(-angle, 2))
                finally:
                    self._loading_controls = False
            self.store_params()
            self.status.set(
                f"Autoalineado sugerido con {n} coincidencias: {scale:.1f}% | "
                f"X={dx:+.1f} mm | Y={dy:+.1f} mm | rotacion detectada {angle:+.2f} grados. "
                "Verifica los margenes antes de exportar."
            )
            self.schedule_preview()
        except Exception as exc:
            messagebox.showwarning("No se pudo autoalinear", str(exc))
        finally:
            self.root.configure(cursor="")

    def save_result(self):
        if not self.ref_doc or not self.scan_doc:
            messagebox.showinfo("Faltan PDF", "Abre el PDF digital y el escaneado")
            return
        self.normalize_rotation_input()
        self.store_params()
        excluded = self.excluded_pages_for_export()
        if self.scan_doc.page_count <= len(excluded):
            messagebox.showwarning(
                "No hay paginas",
                "Todas las paginas quedarian eliminadas. "
                "Desmarca la eliminacion masiva o conserva al menos una pagina.")
            return
        suggested = Path(self.scan_filename).stem + "_ESCALADO.pdf"
        filename = filedialog.asksaveasfilename(
            title="Guardar PDF escaneado ajustado", initialfile=suggested,
            defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
        )
        if not filename:
            return
        if os.path.abspath(filename).lower() in (
            os.path.abspath(self.scan_filename).lower(), os.path.abspath(self.ref_filename).lower()
        ):
            messagebox.showerror("Archivo protegido", "No puedes sobrescribir ninguno de los PDF originales")
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            export_pdf(self.scan_doc, self.ref_doc, self.params, filename,
                       per_page=self.per_page_var.get(),
                       page_params=self.page_params, excluded_pages=excluded,
                       reference_pages=self.reference_pages)
            with fitz.open(filename) as check:
                pages = check.page_count
                has_text = bool(check[0].get_text().strip()) if pages else False
            self.status.set(f"Exportado correctamente: {filename}")
            extra = "Se conservo el contenido PDF y la capa de texto existente, si la habia." if has_text else (
                "No se detecto texto extraible en la primera pagina; si necesitas parseo, "
                "ejecuta OCR despues de ajustar."
            )
            messagebox.showinfo("PDF exportado", f"Guardado: {filename}\n"
                                f"Paginas: {pages}\n"
                                f"Paginas omitidas: {len(excluded)}\n\n{extra}")
        except Exception as exc:
            messagebox.showerror("Fallo al exportar", str(exc))
        finally:
            self.root.configure(cursor="")


if __name__ == "__main__":
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()
