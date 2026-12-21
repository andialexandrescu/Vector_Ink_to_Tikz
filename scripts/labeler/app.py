from pathlib import Path
import argparse
import io
import json
import re
import sys
import subprocess
import tempfile
import hashlib
import math
from flask import (Flask, jsonify, render_template, request, send_file, abort)  # type: ignore
import pymupdf  # type: ignore
import base64
import os
from openai import OpenAI  # type: ignore
import difflib
import concurrent.futures
import numpy as np  # type: ignore
from PIL import Image, ImageDraw
import shutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from segmenter import (parse_inkml, segment_tex, segment_strokes,
                       band_bbox, all_bbox, downsample_polyline)

LABELS_DIR = HERE / "labels"
LABELS_DIR.mkdir(exist_ok=True)
SUMMARY_FALLBACK_DPI = 150

def find_root(start: Path) -> Path:
    start = start.resolve()
    for c in (start, *start.parents):
        if (c / "data" / "finetuning").is_dir():
            return c
    raise FileNotFoundError("data/finetuning not found")

ROOT = find_root(HERE)
DATA_ROOT = ROOT / "data" / "finetuning"

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()

def _label_filename(key: str) -> str:
    return _norm(key).replace(" ", "_").replace("/", "_") + ".json"

def _kraken_python_command():
    configured_python = os.environ.get("KRAKEN_PYTHON")
    if configured_python:
        executable = Path(configured_python).expanduser()
        if not executable.is_file():
            raise FileNotFoundError(f"KRAKEN_PYTHON does not exist: {executable}")
        return [str(executable)]

    conda_prefix = Path(sys.executable).resolve().parents[2]
    sibling_python = conda_prefix / os.environ.get("KRAKEN_ENV", "kraken_env") / "bin" / "python"
    if sibling_python.is_file():
        return [str(sibling_python)]

    conda = shutil.which("conda")
    if conda:
        return [
            conda, "run", "--no-capture-output", "-n",
            os.environ.get("KRAKEN_ENV", "kraken_env"), "python",
        ]
    raise FileNotFoundError(
        "Kraken Python was not found, set KRAKEN_PYTHON or make the kraken_env Conda environment available"
    )

def _stroke_coverage(stroke_bbox, region_bbox):
    sx0, sy0, sx1, sy1 = stroke_bbox
    rx0, ry0, rx1, ry1 = region_bbox
    intersection_width = max(0.0, min(sx1, rx1) - max(sx0, rx0))
    intersection_height = max(0.0, min(sy1, ry1) - max(sy0, ry0))
    intersection = intersection_width * intersection_height
    stroke_area = max(0.0, sx1 - sx0) * max(0.0, sy1 - sy0)
    center_inside = (
        rx0 <= (sx0 + sx1) / 2 <= rx1
        and ry0 <= (sy0 + sy1) / 2 <= ry1
    )
    return center_inside, intersection / max(stroke_area, 1e-6)

def _region_kind(source, class_name):
    if source == "kraken":
        return "text"
    return {
        "formula": "equation",
        "table": "table",
        "image": "diagram",
        "graph": "diagram",
        "annotation": "annotation",
    }.get(class_name.lower(), "other")

def _choose_tiled_dpi(page_rect, max_tiles=48):
    tile_size = 1024
    step = int(tile_size * 0.75)

    def axis_tiles(length, dpi):
        pixels = math.ceil(length * dpi / 72)
        return 1 if pixels <= tile_size else math.ceil((pixels - tile_size) / step) + 1

    for dpi in range(300, 99, -25):
        tile_count = axis_tiles(page_rect.width, dpi) * axis_tiles(page_rect.height, dpi)
        if tile_count <= max_tiles:
            return dpi
    return 100

def _choose_kraken_dpi(page_rect, min_dpi=100, max_dpi=300, max_side_px=4000):
    page_side = max(page_rect.width, page_rect.height)
    if page_side <= 0:
        return max_dpi
    dpi = math.floor(max_side_px * 72 / page_side)
    return max(min_dpi, min(max_dpi, dpi))


def _make_proposed_bands(proposals, strokes, ink_bbox, pdf_ink_bbox):
    ix0, iy0, ix1, iy1 = ink_bbox
    px0, py0, px1, py1 = pdf_ink_bbox
    sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
    sy = (py1 - py0) / max(iy1 - iy0, 1e-6)

    for proposal in proposals:
        x0, y0, x1, y1 = proposal["detector_bbox_pdf"]
        proposal["bbox"] = [
            ((x0 - px0) / sx) + ix0,
            ((y0 - py0) / sy) + iy0,
            ((x1 - px0) / sx) + ix0,
            ((y1 - py0) / sy) + iy0,
        ]

    stroke_boxes = []
    for stroke_id, stroke in enumerate(strokes):
        if len(stroke) == 0:
            continue
        stroke_boxes.append((
            stroke_id,
            [
                float(stroke[:, 0].min()),
                float(stroke[:, 1].min()),
                float(stroke[:, 0].max()),
                float(stroke[:, 1].max()),
            ],
        ))

    assigned = {id(proposal): [] for proposal in proposals}
    for source in ("kraken", "yolo"):
        source_proposals = [p for p in proposals if p["source"] == source]
        for stroke_id, stroke_bbox in stroke_boxes:
            candidates = []
            for proposal in source_proposals:
                center_inside, coverage = _stroke_coverage(stroke_bbox, proposal["bbox"])
                if center_inside or coverage > 0.3:
                    x0, y0, x1, y1 = proposal["bbox"]
                    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                    candidates.append((
                        center_inside,
                        coverage,
                        -area,
                        proposal.get("detector_conf") or 0.0,
                        proposal,
                    ))
            if candidates:
                winner = max(candidates, key=lambda item: item[:4])[4]
                assigned[id(winner)].append(stroke_id)

    bands = []
    for index, proposal in enumerate(proposals):
        stroke_ids = assigned[id(proposal)]
        if not stroke_ids:
            continue
        bbox = band_bbox(strokes, stroke_ids)
        polylines = []
        for stroke_id in stroke_ids:
            polyline = downsample_polyline(strokes[stroke_id])
            if polyline:
                polylines.append(polyline)
        if not bbox or not polylines:
            continue
        source = proposal["source"]
        bands.append({
            "id": f"{source}_{index:03d}",
            "source": source,
            "region_kind": proposal["region_kind"],
            "stroke_ids": stroke_ids,
            "bbox": bbox,
            "polylines": polylines,
            "detector_class": proposal["detector_class"],
            "detector_conf": proposal.get("detector_conf", 0.0),
            "detector_bbox_pdf": proposal["detector_bbox_pdf"],
            "detector_bbox_px": proposal["detector_bbox_px"],
            "detector_dpi": proposal["detector_dpi"],
            "target_latex": "PENDING",
            "text": "PENDING",
            "type": "TEXT",
            "ignored": False,
        })

    bands.sort(key=lambda band: (band["bbox"][1], band["bbox"][0], band["source"]))
    return bands


def _make_pdf_text_bands(pdf_texts, ink_bbox, pdf_ink_bbox):
    ix0, iy0, ix1, iy1 = ink_bbox
    px0, py0, px1, py1 = pdf_ink_bbox
    sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
    sy = (py1 - py0) / max(iy1 - iy0, 1e-6)

    bands = []
    for text in pdf_texts:
        x0, y0, x1, y1 = text["bbox"]
        bands.append({
            "id": text["id"],
            "source": "pdf_text",
            "region_kind": "text",
            "stroke_ids": [],
            "bbox": [
                ((x0 - px0) / sx) + ix0,
                ((y0 - py0) / sy) + iy0,
                ((x1 - px0) / sx) + ix0,
                ((y1 - py0) / sy) + iy0,
            ],
            "polylines": [],
            "detector_class": "typed_text",
            "detector_conf": 1.0,
            "detector_bbox_pdf": list(text["bbox"]),
            "detector_bbox_px": None,
            "detector_dpi": None,
            "target_latex": "PENDING",
            "text": text.get("text", ""),
            "type": "TEXT",
            "ignored": False,
            "is_typed": True,
        })
    return bands

def _make_band_summary(page_stem, bands):
    summary_bands = []
    source_codes = {
        "kraken": "k",
        "yolo": "y",
        "doclayout": "y",
        "pdf_text": "p",
        "manual": "m",
    }
    for band in bands:
        stroke_ids = band.get("stroke_ids") or []
        detector_bbox_px = band.get("detector_bbox_px")
        detector_conf = band.get("detector_conf")
        detector_bbox_pdf = band.get("detector_bbox_pdf")
        detector_dpi = band.get("detector_dpi")
        region_kind = band.get("region_kind") or "other"
        detector_class = band.get("detector_class")
        links = band.get("links")
        children = band.get("children")
        if detector_bbox_px is not None:
            bbox_px = [int(value) for value in detector_bbox_px]
        elif detector_bbox_pdf is not None:
            bbox_dpi = (
                detector_dpi
                if detector_dpi is not None
                else SUMMARY_FALLBACK_DPI
            )
            bbox_px = [int(value * bbox_dpi / 72) for value in detector_bbox_pdf]
        else:
            bbox_px = None
        summary_band = {
            "id": band["id"],
            "src": source_codes.get(band.get("source"), "o"),
            "rk": region_kind,
            "ns": len(stroke_ids),
            "bb": bbox_px,
        }
        if band.get("ignored"):
            summary_band["ign"] = True
        for source_key, summary_key in (("target_latex", "tex"), ("text", "txt")):
            value = band.get(source_key)
            if value and value != "PENDING":
                summary_band[summary_key] = str(value)[:40]
        if detector_class is not None and detector_class != region_kind:
            summary_band["cls"] = detector_class
        if detector_conf is not None:
            summary_band["conf"] = round(detector_conf, 2)
        if isinstance(links, list) and links:
            summary_band["lnk"] = links
        if isinstance(children, list) and children:
            summary_band["chd"] = children
        summary_bands.append(dict(sorted(summary_band.items())))

    return {
        "page": page_stem,
        "n": len(summary_bands),
        "bands": summary_bands,
    }

def build_courses():
    d = {".pdf": {}, ".tex": {}, ".inkml": {}}
    for ext in d:
        for p in DATA_ROOT.rglob(f"*{ext}"):
            d[ext][_norm(p.stem)] = p
    keys = sorted(set(d[".pdf"]) & set(d[".tex"]) & set(d[".inkml"]))
    return {k: {"pdf": d[".pdf"][k], "tex": d[".tex"][k], "inkml": d[".inkml"][k]}
            for k in keys}

def _pdf_text_spans(pdf_path: Path):
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    dict_data = page.get_text("dict")
    spans = []
    idx = 0

    header_regex = re.compile(
        r"(ML Module|Course \d+|"
        r"\d{1,2}\s(January|February|March|April|May|June|July|August|September|October|November|December)\s\d{4}|"
        r"^\d{1,2}:\d{2}$)",
        re.IGNORECASE
    )

    for block in dict_data.get("blocks", []):
        if "lines" not in block:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                txt = span.get("text", "").strip()
                bbox = span["bbox"]
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]

                if not txt or len(txt) <= 2:
                    continue
                if w < 15 or h < 8:
                    continue
                if header_regex.search(txt):
                    continue

                spans.append({
                    "id": f"txt_{idx}",
                    "text": txt,
                    "bbox": list(bbox),
                })
                idx += 1

    return spans

app = Flask(__name__, template_folder=str(HERE / "templates"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/courses")
def api_courses():
    return jsonify([{"key": k} for k in build_courses().keys()])

def _get_course(key: str):
    cs = build_courses()
    if key not in cs:
        abort(404)
    return cs[key]

def _page_size(pdf_path: Path):
    doc = pymupdf.open(pdf_path)
    r = doc[0].rect
    return [r.width, r.height]

def _pdf_ink_bbox(pdf_path: Path):
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    drawings = page.get_drawings()

    text_blocks = page.get_text("blocks")
    header_y_max = 0
    for b in text_blocks:
        if "Thursday" in b[4] or "ML Module" in b[4]:
            header_y_max = max(header_y_max, b[3])

    xs0, ys0, xs1, ys1 = [], [], [], []

    for d in drawings:
        r = pymupdf.Rect(d["rect"])

        if r.width > page.rect.width * 0.9 and r.height > page.rect.height * 0.9:
            continue

        if r.y1 < header_y_max + 10:
            continue

        xs0.append(r.x0)
        ys0.append(r.y0)
        xs1.append(r.x1)
        ys1.append(r.y1)

    if not xs0:
        return [0, 0, page.rect.width, page.rect.height]
    return [min(xs0), min(ys0), max(xs1), max(ys1)]

@app.route("/api/courses/<path:key>/page.png")
def api_page(key):
    c = _get_course(key)
    doc = pymupdf.open(c["pdf"])
    page = doc[0]
    dpi = 72 if page.rect.height > 5000 else 150
    pix = page.get_pixmap(dpi=dpi)
    return send_file(io.BytesIO(pix.tobytes("png")), mimetype="image/png")

@app.route("/api/courses/<path:key>/segments", methods=["POST"])
def api_segments(key):
    c = _get_course(key)
    opts = request.get_json() or {}
    mode = opts.get("mode", "gap")
    target_n = int(opts.get("target_n", 10))
    gap_factor = float(opts.get("gap_factor", 1.2))
    time_gap = float(opts.get("time_gap", 1.5))

    strokes = parse_inkml(c["inkml"])
    bands = segment_strokes(strokes, mode=mode, target_n=target_n,
                            gap_factor=gap_factor, time_gap=time_gap)
    tex = c["tex"].read_text(errors="replace")
    blocks = segment_tex(tex)

    band_data = []
    for i, stroke_ids in enumerate(bands):
        polylines = []
        for si in stroke_ids:
            pl = downsample_polyline(strokes[si])
            if pl:
                polylines.append(pl)
        band_data.append({
            "id": f"b_{i:03d}",
            "stroke_ids": stroke_ids,
            "bbox": band_bbox(strokes, stroke_ids),
            "polylines": polylines,
        })

    all_strokes_data = []
    for i, s in enumerate(strokes):
        if len(s) == 0:
            continue
        bbox = [float(s[:, 0].min()), float(s[:, 1].min()),
                float(s[:, 0].max()), float(s[:, 1].max())]
        pl = downsample_polyline(s)
        if pl:
            all_strokes_data.append({"id": i, "bbox": bbox, "polylines": [pl]})

    block_data = [{"id": b.id, "kind": b.kind, "start": b.start,
                   "end": b.end, "text": b.text} for b in blocks]

    return jsonify({
        "bands": band_data,
        "tex_blocks": block_data,
        "page_size": _page_size(c["pdf"]),
        "ink_bbox": all_bbox(strokes),
        "pdf_ink_bbox": _pdf_ink_bbox(c["pdf"]),
        "n_strokes": len(strokes),
        "all_strokes": all_strokes_data,
        "pdf_texts": _pdf_text_spans(c["pdf"]),
    })

@app.route("/api/render_tikz", methods=["POST"])
def api_render_tikz():
    data = request.get_json()
    code = data.get("code", "")
    if not code.strip():
        return jsonify({"error": "Empty code"}), 400

    cache_dir = HERE / "cache"
    cache_dir.mkdir(exist_ok=True)
    code_hash = hashlib.sha256(("preview-crop-v1\n" + code).encode("utf-8")).hexdigest()
    png_path = cache_dir / f"{code_hash}.png"

    if not png_path.exists():
        latex = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath, amssymb, xcolor}
\usepackage{tikz}
\usepackage{graphicx}
\usepackage[active,tightpage]{preview}
\setlength\PreviewBorder{2mm}
\usetikzlibrary{positioning, trees, arrows.meta, decorations.pathreplacing, calc}
\pagestyle{empty}
\begin{document}
\begin{preview}
""" + code + r"""
\end{preview}
\end{document}"""

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_file = Path(tmpdir) / "doc.tex"
            tex_file.write_text(latex, encoding="utf-8")

            try:
                res = subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file.name],
                    cwd=tmpdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, timeout=20,
                )

                if res.returncode != 0:
                    error_log = res.stdout[-2000:] if res.stdout else "Unknown error"
                    print(f"\n--- LATEX ERROR ---\n{error_log}\n-------------------")
                    return jsonify({"error": f"LaTeX compilation failed:\n\n{error_log}"}), 500

                pdf_path = Path(tmpdir) / "doc.pdf"
                if not pdf_path.exists():
                    return jsonify({"error": "PDF not generated"}), 500

                doc = pymupdf.open(pdf_path)
                page = doc[0]

                bbox_log = page.get_bboxlog()
                if bbox_log:
                    rect = pymupdf.Rect(bbox_log[0][1])
                    for item in bbox_log[1:]:
                        rect |= pymupdf.Rect(item[1])
                    rect.x0 = max(0, rect.x0 - 10)
                    rect.y0 = max(0, rect.y0 - 10)
                    rect.x1 = min(page.rect.width, rect.x1 + 10)
                    rect.y1 = min(page.rect.height, rect.y1 + 10)
                else:
                    rect = page.rect

                pix = page.get_pixmap(dpi=150, clip=rect)
                pix.save(str(png_path))

            except FileNotFoundError:
                print("\n--- ERROR: pdflatex not found in PATH ---\n")
                return jsonify({"error": "pdflatex not found! Please install LaTeX (e.g., TeX Live or MiKTeX) and ensure it is in your system PATH."}), 500
            except Exception as e:
                print(f"\n--- SERVER ERROR ---\n{e}\n")
                return jsonify({"error": f"Server Error: {str(e)}"}), 500

    return send_file(png_path, mimetype="image/png")

@app.route("/api/courses/<path:key>/auto_label", methods=["POST"])
def auto_label(key):
    data = request.get_json(silent=True) or {}
    strategy = data.get("strategy", "hybrid")
    if strategy != "hybrid":
        return jsonify({"error": "only 'hybrid' strategy is supported"}), 400

    c = _get_course(key)
    doc = pymupdf.open(c["pdf"])
    page = doc[0]
    strokes = parse_inkml(c["inkml"])
    pdf_ink_bbox = _pdf_ink_bbox(c["pdf"])
    ink_bbox = all_bbox(strokes)
    if not pdf_ink_bbox or not ink_bbox:
        return jsonify({"error": "Missing bounding box data."}), 500

    try:
        kraken_python = _kraken_python_command()
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503

    yolo_dpi = _choose_tiled_dpi(page.rect)
    kraken_dpi = _choose_kraken_dpi(page.rect)
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            kraken_image = Path(temp_dir) / "kraken_page.png"
            kraken_pix = page.get_pixmap(dpi=kraken_dpi)
            kraken_pix.save(str(kraken_image))
            yolo_image = kraken_image
            if yolo_dpi != kraken_dpi:
                yolo_image = Path(temp_dir) / "yolo_page.png"
                page.get_pixmap(dpi=yolo_dpi).save(str(yolo_image))

            full_yolo_result = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "doclayout_worker.py"),
                    str(kraken_image),
                    "--strategy",
                    "full",
                ],
                cwd=HERE,
                capture_output=True,
                text=True,
                check=True,
                timeout=180,
            )
            tiled_yolo_result = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "doclayout_worker.py"),
                    str(yolo_image),
                    "--strategy",
                    "tiled",
                ],
                cwd=HERE,
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
            kraken_result = subprocess.run(
                kraken_python + [str(HERE / "kraken_worker.py"), str(kraken_image)],
                cwd=HERE,
                capture_output=True,
                text=True,
                check=True,
                timeout=240,
            )
    except subprocess.TimeoutExpired as error:
        worker = "Kraken" if "kraken_worker.py" in str(error.cmd) else "DocLayout-YOLO"
        return jsonify({"error": f"{worker} timed out while creating region proposals."}), 504
    except subprocess.CalledProcessError as error:
        worker = "Kraken" if "kraken_worker.py" in str(error.cmd) else "DocLayout-YOLO"
        details = (error.stderr or error.stdout or str(error))[-1500:]
        return jsonify({"error": f"{worker} failed: {details}"}), 502

    try:
        yolo_data_by_strategy = {
            "full": json.loads(full_yolo_result.stdout),
        }
        if tiled_yolo_result is not None:
            yolo_data_by_strategy["tiled"] = json.loads(tiled_yolo_result.stdout)
        kraken_data = json.loads(kraken_result.stdout)
    except json.JSONDecodeError as error:
        return jsonify({"error": f"A region worker returned invalid JSON: {error}"}), 502

    page_width, page_height = page.rect.width, page.rect.height
    kraken_width, kraken_height = kraken_pix.width, kraken_pix.height

    def to_pdf_bbox(pixel_bbox, image_width, image_height):
        x0, y0, x1, y1 = pixel_bbox
        return [
            max(0.0, min(page_width, x0 * page_width / image_width)),
            max(0.0, min(page_height, y0 * page_height / image_height)),
            max(0.0, min(page_width, x1 * page_width / image_width)),
            max(0.0, min(page_height, y1 * page_height / image_height)),
        ]

    supported_classes = {"formula", "table", "image", "graph", "annotation"}
    proposals = []
    raw_detections = []
    for inference_strategy, yolo_data in yolo_data_by_strategy.items():
        image_width, image_height = yolo_data["image_size"]
        inference_dpi = kraken_dpi if inference_strategy == "full" else yolo_dpi
        for detection in yolo_data["detections"]:
            class_name = detection["class_name"]
            supported = class_name.lower() in supported_classes
            pixel_bbox = detection["bbox"]
            pdf_bbox = to_pdf_bbox(pixel_bbox, image_width, image_height)
            raw_detections.append({
                "id": f"yolo_raw_{len(raw_detections):03d}",
                "source": "yolo",
                "inference_strategy": inference_strategy,
                "class_name": class_name,
                "confidence": detection["confidence"],
                "bbox_pdf": pdf_bbox,
                "bbox_px": pixel_bbox,
                "image_size": [image_width, image_height],
                "dpi": inference_dpi,
                "tile_id": detection.get("tile_id"),
                "used_for_proposal": supported,
            })
            if supported:
                proposals.append({
                    "source": "yolo",
                    "detector_class": class_name,
                    "detector_conf": detection["confidence"],
                    "detector_bbox_pdf": pdf_bbox,
                    "detector_bbox_px": pixel_bbox,
                    "detector_dpi": inference_dpi,
                    "region_kind": _region_kind("yolo", class_name),
                })

    for detection in kraken_data["detections"]:
        pixel_bbox = detection["bbox"]
        pdf_bbox = to_pdf_bbox(pixel_bbox, kraken_width, kraken_height)
        raw_detections.append({
            "id": f"kraken_raw_{len(raw_detections):03d}",
            "source": "kraken",
            "class_name": "text",
            "confidence": None,
            "bbox_pdf": pdf_bbox,
            "bbox_px": pixel_bbox,
            "image_size": [kraken_width, kraken_height],
            "dpi": kraken_dpi,
            "used_for_proposal": True,
        })
        proposals.append({
            "source": "kraken",
            "detector_class": "text",
            "detector_conf": None,
            "detector_bbox_pdf": pdf_bbox,
            "detector_bbox_px": pixel_bbox,
            "detector_dpi": kraken_dpi,
            "region_kind": "text",
        })

    new_bands = _make_proposed_bands(proposals, strokes, ink_bbox, pdf_ink_bbox)
    pdf_texts = _pdf_text_spans(c["pdf"])
    pdf_text_bands = _make_pdf_text_bands(pdf_texts, ink_bbox, pdf_ink_bbox)
    new_bands.extend(pdf_text_bands)
    new_bands.sort(key=lambda band: (band["bbox"][1], band["bbox"][0], band["source"]))

    label_path = LABELS_DIR / _label_filename(key)
    existing = (
        json.loads(label_path.read_text(encoding="utf-8"))
        if label_path.exists()
        else {"bands": [], "tex_blocks": [], "links": []}
    )

    existing["bands"] = new_bands
    existing["links"] = []
    existing["detector_detections"] = raw_detections
    existing["proposal_diagnostics"] = {
        "strategy": strategy,
        "yolo_dpi": yolo_dpi,
        "kraken_dpi": kraken_dpi,
        "tile_size": 1024 if strategy == "hybrid" else None,
        "tile_overlap": 0.25 if strategy == "hybrid" else None,
        "yolo_class_names": yolo_data_by_strategy["full"]["class_names"],
        "yolo_full_detections": len(yolo_data_by_strategy["full"]["detections"]),
        "yolo_tiled_detections": (
            len(yolo_data_by_strategy["tiled"]["detections"])
            if "tiled" in yolo_data_by_strategy else 0
        ),
        "yolo_detections": sum(
            len(result["detections"]) for result in yolo_data_by_strategy.values()
        ),
        "yolo_used": sum(
            1 for detection in raw_detections
            if detection["source"] == "yolo" and detection["used_for_proposal"]
        ),
        "kraken_detections": len(kraken_data["detections"]),
        "bands_with_strokes": sum(bool(band.get("stroke_ids")) for band in new_bands),
        "pdf_text_bands": len(pdf_text_bands),
    }

    tex = c["tex"].read_text(errors="replace")
    blocks = segment_tex(tex)
    block_data = [
        {"id": b.id, "kind": b.kind, "start": b.start, "end": b.end, "text": b.text}
        for b in blocks
    ]
    existing["tex_blocks"] = block_data
    summary = _make_band_summary(label_path.stem, new_bands)
    summary_json_path = LABELS_DIR / f"{label_path.stem}_summary.json"
    summary_json = json.dumps(summary, separators=(",", ":"), ensure_ascii=False)

    if not app.config.get("SUMMARY_ONLY", False):
        proposal_path = LABELS_DIR / "proposals" / strategy / _label_filename(key)
        proposal_path.parent.mkdir(parents=True, exist_ok=True)
        proposal_path.write_text(json.dumps({
            "course_key": key,
            "strategy": strategy,
            "bands": new_bands,
            "detector_detections": raw_detections,
            "proposal_diagnostics": existing["proposal_diagnostics"],
        }, indent=2), encoding="utf-8")
        label_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    summary_json_path.write_text(summary_json, encoding="utf-8")
    summary_json_bytes = summary_json_path.stat().st_size

    all_strokes_data = []
    for i, s in enumerate(strokes):
        if len(s) == 0:
            continue
        s_bbox = [float(s[:, 0].min()), float(s[:, 1].min()),
                  float(s[:, 0].max()), float(s[:, 1].max())]
        pl = downsample_polyline(s)
        if pl:
            all_strokes_data.append({"id": i, "bbox": s_bbox, "polylines": [pl]})

    print(f"summary.json bytes={summary_json_bytes}")
    if summary_json_bytes > 6144:
        print(f"[WARN] summary.json bytes={summary_json_bytes} > 6144")

    return jsonify({
        "bands": existing["bands"],
        "links": existing["links"],
        "detector_detections": raw_detections,
        "proposal_diagnostics": existing["proposal_diagnostics"],
        "tex_blocks": block_data,
        "page_size": _page_size(c["pdf"]),
        "ink_bbox": all_bbox(strokes),
        "pdf_ink_bbox": _pdf_ink_bbox(c["pdf"]),
        "n_strokes": len(strokes),
        "all_strokes": all_strokes_data,
        "pdf_texts": pdf_texts,
    })

@app.route("/api/courses/<path:key>/gpt_associate", methods=["POST"])
def gpt_associate(key):
    c = _get_course(key)
    data = request.get_json() or {}
    bands = data.get("bands", [])
    if not bands:
        return jsonify({"error": "Missing bands"}), 400

    strokes = parse_inkml(c["inkml"])
    ink_bbox = all_bbox(strokes)
    pdf_ink_bbox = _pdf_ink_bbox(c["pdf"])
    if not ink_bbox or not pdf_ink_bbox:
        return jsonify({"error": "Missing coordinate mapping data."}), 500

    if not isinstance(bands, list):
        return jsonify({"error": "bands must be a list"}), 400
    active_bands = [band for band in bands if isinstance(band, dict) and not band.get("ignored", False)]
    if not active_bands:
        return jsonify({"error": "No active bands to match."}), 400
    band_ids = [band.get("id") for band in active_bands]
    if any(not isinstance(band_id, str) or not band_id for band_id in band_ids):
        return jsonify({"error": "Every active band must have a non-empty ID."}), 400
    if len(set(band_ids)) != len(band_ids):
        return jsonify({"error": "Band IDs must be unique."}), 400
    for band in active_bands:
        bbox = band.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bbox)
            or bbox[2] <= bbox[0]
            or bbox[3] <= bbox[1]
        ):
            return jsonify({"error": f"Band {band.get('id', '(unknown)')} has an invalid bounding box."}), 400

    tex = c["tex"].read_text(errors="replace")
    parsed_blocks = segment_tex(tex)
    tex_blocks = [
        {"id": block.id, "kind": block.kind, "text": block.text}
        for block in parsed_blocks
    ]
    if not tex_blocks:
        return jsonify({"error": "No TeX blocks are available for matching."}), 400
    if not os.environ.get("OPENAI_API_KEY"):
        return jsonify({"error": "OPENAI_API_KEY is not configured."}), 503

    doc = pymupdf.open(c["pdf"])
    page = doc[0]
    px0, py0, px1, py1 = pdf_ink_bbox
    ix0, iy0, ix1, iy1 = ink_bbox
    sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
    sy = (py1 - py0) / max(iy1 - iy0, 1e-6)

    kind_map = {
        "text": {"text", "list"},
        "equation": {"math", "tikz"},
        "diagram": {"tikz", "figure", "table", "math"},
        "table": {"table", "tikz"},
    }
    ordered_bands = sorted(
        active_bands,
        key=lambda band: (band["bbox"][1] + band["bbox"][3]) / 2,
    )
    candidates_by_band = {}
    candidate_ids_by_band = {}
    for index, band in enumerate(ordered_bands):
        matching = [
            block for block in tex_blocks
            if block["kind"] in kind_map.get(band.get("region_kind"), set())
        ]
        if not matching:
            matching = tex_blocks
        if len(matching) > 8:
            expected = round(
                index / max(len(ordered_bands) - 1, 1) * (len(matching) - 1)
            )
            start = max(0, min(len(matching) - 8, expected - 3))
            matching = matching[start:start + 8]
        candidates_by_band[band["id"]] = matching
        candidate_ids_by_band[band["id"]] = {block["id"] for block in matching}

    def make_crop(band):
        bx0, by0, bx1, by1 = band["bbox"]
        pdf_x0, pdf_y0 = (bx0 - ix0) * sx + px0, (by0 - iy0) * sy + py0
        pdf_x1, pdf_y1 = (bx1 - ix0) * sx + px0, (by1 - iy0) * sy + py0
        padding = max(18.0, (pdf_x1 - pdf_x0) * 0.2, (pdf_y1 - pdf_y0) * 0.2)
        crop = pymupdf.Rect(
            max(page.rect.x0, pdf_x0 - padding),
            max(page.rect.y0, pdf_y0 - padding),
            min(page.rect.x1, pdf_x1 + padding),
            min(page.rect.y1, pdf_y1 + padding),
        )
        pixmap = page.get_pixmap(dpi=200, clip=crop)
        image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((1, 1, image.width - 2, image.height - 2), outline="#dc2626", width=4)
        draw.text((8, 8), str(band["id"]), fill="#dc2626", stroke_width=2, stroke_fill="white")
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=85)
        return base64.b64encode(encoded.getvalue()).decode("ascii")

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    allowed_band_ids = {band["id"] for band in active_bands}
    new_links = []
    seen_links = set()
    for batch_start in range(0, len(ordered_bands), 4):
        batch = ordered_bands[batch_start:batch_start + 4]
        descriptions = []
        content = []
        for band in batch:
            band_candidates = candidates_by_band[band["id"]]
            descriptions.append(
                f"Band {band['id']} (region kind: {band.get('region_kind', 'unknown')}) "
                f"can match only these TeX blocks:\n" + "\n".join(
                    f"- {block['id']} ({block['kind']}): {block['text'][:1200]}"
                    for block in band_candidates
                )
            )
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{make_crop(band)}"},
            })

        prompt = f"""
Each attached image is a padded local crop for one handwritten region. Its red border label is the exact band ID.
Match a band only to one of the TeX block IDs explicitly listed for that band below.
Use the local visual evidence and TeX content. Prefer granular child regions over overlapping containers,
do not reuse a block for substantially overlapping bands, and omit uncertain matches.
Return a JSON object with a "links" array; each link must contain exact "band_id", exact
"tex_block_id", and a brief "reasoning" sentence.

{chr(10).join(descriptions)}
"""
        content.insert(0, {"type": "text", "text": prompt})
        response = client.chat.completions.create(
            model="gpt-4o",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Match handwritten document crops to supplied TeX blocks. Never invent IDs."},
                {"role": "user", "content": content},
            ],
            max_tokens=2500,
            temperature=0.0,
        )
        response_content = response.choices[0].message.content
        if not isinstance(response_content, str):
            return jsonify({"error": "GPT returned an empty response."}), 502
        try:
            result = json.loads(response_content)
        except json.JSONDecodeError as error:
            return jsonify({"error": f"GPT returned invalid JSON: {error}"}), 502
        returned_links = result.get("links", []) if isinstance(result, dict) else []
        if not isinstance(returned_links, list):
            return jsonify({"error": "GPT response must contain a links array."}), 502
        for item in returned_links:
            if not isinstance(item, dict):
                continue
            band_id = item.get("band_id")
            tex_block_id = item.get("tex_block_id")
            if (
                band_id not in allowed_band_ids
                or tex_block_id not in candidate_ids_by_band.get(band_id, set())
                or (band_id, tex_block_id) in seen_links
            ):
                continue
            seen_links.add((band_id, tex_block_id))
            new_links.append({
                "id": f"gpt_{len(new_links)}",
                "band_ids": [band_id],
                "tex_block_ids": [tex_block_id],
                "type": "GPT",
                "meta": {"reasoning": str(item.get("reasoning", ""))},
            })

    return jsonify({"links": new_links})

@app.route("/api/courses/<path:key>/labels", methods=["GET", "POST"])
def api_labels(key):
    p = LABELS_DIR / _label_filename(key)
    if request.method == "POST":
        p.write_text(json.dumps(request.get_json(), indent=2), encoding="utf-8")
        return jsonify({"ok": True, "path": str(p)})
    if p.exists():
        return jsonify(json.loads(p.read_text(encoding="utf-8")))
    return jsonify(None)

@app.route("/report/<path:key>")
def report(key):
    return render_template("report.html", course_key=key)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="write only compact autolabel summary files",
    )
    args = parser.parse_args()
    app.config["SUMMARY_ONLY"] = args.summary_only
    app.run(host="127.0.0.1", port=5000, debug=True)