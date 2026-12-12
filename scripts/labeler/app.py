from pathlib import Path
import io
import json
import re
import sys
import subprocess
import tempfile
import hashlib
from flask import (Flask, jsonify, render_template, request, send_file, abort)  # type: ignore
import pymupdf  # type: ignore
import base64
import os
from openai import OpenAI  # type: ignore
import difflib
import concurrent.futures
import numpy as np  # type: ignore

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from segmenter import (parse_inkml, segment_tex, segment_strokes,
                       band_bbox, all_bbox, downsample_polyline)

LABELS_DIR = HERE / "labels"
LABELS_DIR.mkdir(exist_ok=True)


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
    code_hash = hashlib.md5(code.encode('utf-8')).hexdigest()
    png_path = cache_dir / f"{code_hash}.png"

    if not png_path.exists():
        latex = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath, amssymb, xcolor}
\usepackage{tikz}
\usepackage{graphicx}
\usepackage[margin=1in, paperwidth=50cm, paperheight=50cm]{geometry}
\usetikzlibrary{positioning, trees, arrows.meta, decorations.pathreplacing, calc}
\pagestyle{empty}
\begin{document}
""" + code + r"""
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

"""
abandoned llm auto-label (preserved for refactor, since the rlsa + projection pipeline is currently more reliable but still imperfect and i don't want to do openai calls for every test)
we used to predict bounding boxes directly on the rendered page, then map them back to inkml strokes
all we got was poor spatial reasoning, hallucinated coordinates and it also grabbed the wrong ink, because GPT-4o Vision can't accurately map pixels to a grid
"""
# def extract_tikz_components(tikz_code):
#     components = []
#
#     for m in re.finditer(r'\\node.*?(?<!\\);(?=\s|$)', tikz_code, re.DOTALL):
#         components.append(m.group(0).strip())
#
#     for m in re.finditer(r'\\draw.*?(?<!\\);(?=\s|$)', tikz_code, re.DOTALL):
#         components.append(m.group(0).strip())
#
#     for m in re.finditer(
#         r'child\s*(?:\[[^\]]*\])?\s*\{\s*node\s*(?:\([^)]+\))?\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',
#         tikz_code, re.DOTALL,
#     ):
#         child_text = re.sub(r'\\\\', ' ', m.group(1))
#         child_text = re.sub(r'\{|\}', '', child_text).strip()
#         components.append(f"% TREE BRANCH leading to: {child_text}")
#
#     return components
#
# @app.route("/api/courses/<path:key>/auto_label_llm", methods=["POST"])
# def auto_label_llm(key):
#     c = _get_course(key)
#     client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "sk-YOUR_KEY_HERE"))
#
#     doc = pymupdf.open(c["pdf"])
#     page = doc[0]
#     page_w, page_h = page.rect.width, page.rect.height
#
#     pix = page.get_pixmap(dpi=150)
#     img_b64 = base64.b64encode(pix.tobytes("jpeg")).decode("utf-8")
#
#     tex = c["tex"].read_text(errors="replace")
#     blocks = segment_tex(tex)
#
#     target_list = []
#     for b in blocks:
#         if b.kind in ["text", "math"]:
#             if b.text.strip():
#                 target_list.append(b.text.strip())
#         elif b.kind == "tikz":
#             components = extract_tikz_components(b.text)
#             target_list.extend(components)
#
#     target_str = "\n---\n".join(target_list)
#
#     prompt = f"""
#     I am building a dataset to train a Sequence-to-Sequence Transformer to map handwriting to LaTeX.
#
#     Look at the provided image of handwritten notes.
#     I have provided a list of exact LaTeX commands extracted from the ground truth .tex file.
#
#     Your task is to find the bounding box for EACH specific item on the image.
#     Do NOT group the whole diagram into one box. Find the individual text nodes, arrows, and connecting lines.
#
#     IMPORTANT INSTRUCTIONS:
#     1. Use a 0 to 1000 coordinate grid for x, y, w, h. (0,0 is top-left).
#     2. If a target is a `\\draw` command, find the arrow or line it represents.
#     3. If a target is a `\\node` command, find the text inside the node.
#     4. If a target is a `% TREE BRANCH leading to: [TEXT]`, find the line that connects the parent node to this [TEXT] node.
#
#     Here are the target LaTeX items:
#     {target_str}
#
#     Return ONLY a JSON object with a "boxes" array.
#     Each box must have:
#     - "target_latex": The exact string from the provided list.
#     - "type": "TEXT", "MATH", or "STRUCTURE"
#     - "x", "y", "w", "h": Integer coordinates.
#     """
#
#     try:
#         response = client.chat.completions.create(
#             model="gpt-4o",
#             response_format={"type": "json_object"},
#             messages=[
#                 {"role": "system", "content": "You are a precise document layout analysis AI. Output integer coordinates [0-1000]."},
#                 {"role": "user", "content": [
#                     {"type": "text", "text": prompt},
#                     {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
#                 ]},
#             ],
#             max_tokens=4000,
#             temperature=0.0,
#         )
#         result = json.loads(response.choices[0].message.content)
#         boxes = result.get("boxes", [])
#
#         raw_ai_path = LABELS_DIR / f"{_norm(key)}_ai_raw.json"
#         raw_ai_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
#
#     except Exception as e:
#         print(f"OpenAI Error: {e}")
#         return jsonify({"error": str(e)}), 500
#
#     strokes = parse_inkml(c["inkml"])
#     all_strokes = []
#     for i, s in enumerate(strokes):
#         if len(s) == 0:
#             continue
#         bbox = [float(s[:, 0].min()), float(s[:, 1].min()),
#                 float(s[:, 0].max()), float(s[:, 1].max())]
#         all_strokes.append({"id": i, "bbox": bbox})
#
#     pdf_ink_bbox = _pdf_ink_bbox(c["pdf"])
#     ink_bbox = all_bbox(strokes)
#
#     if not pdf_ink_bbox or not ink_bbox:
#         return jsonify({"error": "Missing bounding box data."}), 500
#
#     px0, py0, px1, py1 = pdf_ink_bbox
#     ix0, iy0, ix1, iy1 = ink_bbox
#     sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
#     sy = (py1 - py0) / max(iy1 - iy0, 1e-6)
#
#     new_bands = []
#     new_links = []
#
#     for box in boxes:
#         pdf_x0 = (box["x"] / 1000.0) * page_w
#         pdf_y0 = (box["y"] / 1000.0) * page_h
#         pdf_x1 = pdf_x0 + ((box["w"] / 1000.0) * page_w)
#         pdf_y1 = pdf_y0 + ((box["h"] / 1000.0) * page_h)
#
#         ink_x0 = ((pdf_x0 - px0) / sx) + ix0
#         ink_y0 = ((pdf_y0 - py0) / sy) + iy0
#         ink_x1 = ((pdf_x1 - px0) / sx) + ix0
#         ink_y1 = ((pdf_y1 - py0) / sy) + iy0
#
#         selected_strokes = []
#         polylines = []
#         buffer = 15.0
#
#         for s in all_strokes:
#             [sx0, sy0, sx1, sy1] = s["bbox"]
#             if (sx0 <= ink_x1 + buffer and sx1 >= ink_x0 - buffer and
#                     sy0 <= ink_y1 + buffer and sy1 >= ink_y0 - buffer):
#                 selected_strokes.append(s["id"])
#                 pl = downsample_polyline(strokes[s["id"]])
#                 if pl:
#                     polylines.append(pl)
#
#         if selected_strokes:
#             band_id = f"ai_band_{len(new_bands)}_{int(pdf_x0)}"
#             new_bands.append({
#                 "id": band_id,
#                 "stroke_ids": selected_strokes,
#                 "bbox": [ink_x0, ink_y0, ink_x1, ink_y1],
#                 "polylines": polylines,
#             })
#
#             target_text = box.get("target_latex", "<TEXT>")
#
#             nx = pdf_x0 / page_w
#             ny = pdf_y0 / page_h
#             nw = (pdf_x1 - pdf_x0) / page_w
#             nh = (pdf_y1 - pdf_y0) / page_h
#
#             meta_info = {
#                 "stroke_count": len(selected_strokes),
#                 "bbox_norm": [round(nx, 3), round(ny, 3), round(nw, 3), round(nh, 3)],
#                 "pdf_bbox": [pdf_x0, pdf_y0, pdf_x1, pdf_y1],
#             }
#
#             new_links.append({
#                 "id": f"ai_link_{len(new_links)}_{int(pdf_x0)}",
#                 "type": "custom",
#                 "band_ids": [band_id],
#                 "target_type": box.get("type", "TEXT"),
#                 "target_text": target_text,
#                 "meta": meta_info,
#             })
#
#     label_path = LABELS_DIR / _label_filename(key)
#     existing = (json.loads(label_path.read_text(encoding="utf-8"))
#                 if label_path.exists() else {"bands": [], "tex_blocks": [], "links": []})
#
#     existing["bands"].extend(new_bands)
#     existing["links"].extend(new_links)
#     label_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
#
#     return jsonify({"bands": new_bands, "links": new_links})

"""
    classical cv line detection: render inkml strokes to a binary mask (2x scale), apply rlsa to bridge gaps inside lines horizontally and vertically
         directions, then run Y-axis projection profiles to find text-line bands, for each band, run X-axis projection profiles to find word/segment
         columns and finally map the mask-space boxes back to InkML coordinates and select every stroke whose centre or >30% of its area falls inside the box
"""
# @app.route("/api/courses/<path:key>/auto_label", methods=["POST"])
# def auto_label(key):
#     import uuid
#     import numpy as np
#     import cv2

#     c = _get_course(key)

#     strokes = parse_inkml(c["inkml"])

#     pdf_ink_bbox = _pdf_ink_bbox(c["pdf"])
#     ink_bbox = all_bbox(strokes)
#     if not pdf_ink_bbox or not ink_bbox:
#         return jsonify({"error": "Missing bounding box data."}), 500

#     px0, py0, px1, py1 = pdf_ink_bbox
#     ix0, iy0, ix1, iy1 = ink_bbox
#     sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
#     sy = (py1 - py0) / max(iy1 - iy0, 1e-6)

#     scale = 2
#     W = int((ix1 - ix0) * scale) + 20
#     H = int((iy1 - iy0) * scale) + 20
#     mask = np.zeros((H, W), dtype=np.uint8)

#     for s in strokes:
#         if len(s) == 0:
#             continue
#         pts = np.array(
#             [[int((x - ix0) * scale) + 10, int((y - iy0) * scale) + 10]
#              for x, y, _ in s],
#             dtype=np.int32,
#         )
#         cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=2)

#     def apply_rlsa(img, h_thresh=0, v_thresh=0):
#         out = img.copy()
#         if h_thresh > 0:
#             for r in range(out.shape[0]):
#                 row = out[r]
#                 padded = np.pad(row, (1, 1), constant_values=1)
#                 diff = np.diff(padded)
#                 starts = np.where(diff == -1)[0]
#                 ends = np.where(diff == 1)[0]
#                 for start, end in zip(starts, ends):
#                     if end - start <= h_thresh:
#                         out[r, start:end] = 1
#         if v_thresh > 0:
#             for c_ in range(out.shape[1]):
#                 col = out[:, c_]
#                 padded = np.pad(col, (1, 1), constant_values=1)
#                 diff = np.diff(padded)
#                 starts = np.where(diff == -1)[0]
#                 ends = np.where(diff == 1)[0]
#                 for start, end in zip(starts, ends):
#                     if end - start <= v_thresh:
#                         out[start:end, c_] = 1
#         return out

#     h_thresh = 35
#     v_thresh = 10

#     mask_smoothed = apply_rlsa(mask, h_thresh, v_thresh)

#     y_proj = (mask_smoothed.sum(axis=1) > 0).astype(np.int8)
#     y_diff = np.diff(np.concatenate(([0], y_proj, [0])))
#     y_starts = np.where(y_diff == 1)[0]
#     y_ends = np.where(y_diff == -1)[0] - 1

#     bands = []
#     for ys, ye in zip(y_starts, y_ends):
#         line_mask = mask_smoothed[ys:ye + 1, :]
#         x_proj = (line_mask.sum(axis=0) > 0).astype(np.int8)
#         x_diff = np.diff(np.concatenate(([0], x_proj, [0])))
#         x_starts = np.where(x_diff == 1)[0]
#         x_ends = np.where(x_diff == -1)[0] - 1

#         for xs, xe in zip(x_starts, x_ends):
#             if (xe - xs) < 2 or (ye - ys) < 2:
#                 continue

#             bx0 = (xs / scale) + ix0 - 10
#             bx1 = (xe / scale) + ix0 - 10
#             by0 = (ys / scale) + iy0 - 10
#             by1 = (ye / scale) + iy0 - 10

#             selected_strokes = []
#             for i, s in enumerate(strokes):
#                 if len(s) == 0:
#                     continue
#                 sx0, sy0 = float(s[:, 0].min()), float(s[:, 1].min())
#                 sx1, sy1 = float(s[:, 0].max()), float(s[:, 1].max())

#                 cx, cy = (sx0 + sx1) / 2, (sy0 + sy1) / 2

#                 if bx0 <= cx <= bx1 and by0 <= cy <= by1:
#                     selected_strokes.append(i)
#                 else:
#                     inter_x0 = max(bx0, sx0)
#                     inter_y0 = max(by0, sy0)
#                     inter_x1 = min(bx1, sx1)
#                     inter_y1 = min(by1, sy1)
#                     if inter_x1 > inter_x0 and inter_y1 > inter_y0:
#                         inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
#                         stroke_area = (sx1 - sx0) * (sy1 - sy0)
#                         if inter_area / max(stroke_area, 1e-6) > 0.3:
#                             selected_strokes.append(i)

#             if selected_strokes:
#                 bands.append(selected_strokes)

#     new_bands = []
#     for stroke_ids in bands:
#         bbox = band_bbox(strokes, stroke_ids)
#         if not bbox:
#             continue
#         new_bands.append({
#             "id": f"cv_band_{uuid.uuid4().hex[:8]}",
#             "stroke_ids": stroke_ids,
#             "bbox": bbox,
#             "polylines": [downsample_polyline(strokes[sid]) for sid in stroke_ids],
#             "target_latex": "PENDING",
#             "text": "PENDING",
#             "type": "TEXT",
#         })

#     label_path = LABELS_DIR / _label_filename(key)
#     existing = (json.loads(label_path.read_text(encoding="utf-8"))
#                 if label_path.exists() else {"bands": [], "tex_blocks": [], "links": []})
#     existing["bands"] = new_bands
#     existing["links"] = []
#     label_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

#     tex = c["tex"].read_text(errors="replace")
#     blocks = segment_tex(tex)
#     block_data = [{"id": b.id, "kind": b.kind, "start": b.start,
#                    "end": b.end, "text": b.text} for b in blocks]

#     all_strokes_data = []
#     for i, s in enumerate(strokes):
#         if len(s) == 0:
#             continue
#         s_bbox = [float(s[:, 0].min()), float(s[:, 1].min()),
#                   float(s[:, 0].max()), float(s[:, 1].max())]
#         pl = downsample_polyline(s)
#         if pl:
#             all_strokes_data.append({"id": i, "bbox": s_bbox, "polylines": [pl]})

#     return jsonify({
#         "bands": existing["bands"],
#         "links": existing["links"],
#         "tex_blocks": block_data,
#         "page_size": _page_size(c["pdf"]),
#         "ink_bbox": all_bbox(strokes),
#         "pdf_ink_bbox": _pdf_ink_bbox(c["pdf"]),
#         "n_strokes": len(strokes),
#         "all_strokes": all_strokes_data,
#         "pdf_texts": _pdf_text_spans(c["pdf"]),
#     })


@app.route("/api/courses/<path:key>/auto_label", methods=["POST"])
def auto_label(key):
    import uuid
    import tempfile
    import os
    c = _get_course(key)
    
    doc = pymupdf.open(c["pdf"])
    page = doc[0]
    
    strokes = parse_inkml(c["inkml"])
    
    pdf_ink_bbox = _pdf_ink_bbox(c["pdf"]) 
    ink_bbox = all_bbox(strokes)           
    if not pdf_ink_bbox or not ink_bbox:
        return jsonify({"error": "Missing bounding box data."}), 500

    px0, py0, px1, py1 = pdf_ink_bbox
    ix0, iy0, ix1, iy1 = ink_bbox
    sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
    sy = (py1 - py0) / max(iy1 - iy0, 1e-6)

    dpi = 150
    pix = page.get_pixmap(dpi=dpi)
    
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
        pix.save(tmp_img.name)
        tmp_img_path = tmp_img.name

    try:
        result = subprocess.run(
            ["conda", "run", "-n", "kraken_env", "python", "kraken_worker.py", tmp_img_path],
            capture_output=True, text=True, check=True
        )
        kraken_boxes = json.loads(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Kraken failed: {e.stderr}")
        return jsonify({"error": f"Kraken segmentation failed: {e.stderr[:200]}"}), 500
    except Exception as e:
        print(f"Subprocess error: {e}")
        return jsonify({"error": f"Failed to run Kraken: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_img_path):
            os.remove(tmp_img_path)

    new_bands = []
    scale_factor = 72.0 / dpi

    for i, k_box in enumerate(kraken_boxes):
        k_x0, k_y0, k_x1, k_y1 = k_box
        
        pdf_x0 = k_x0 * scale_factor
        pdf_y0 = k_y0 * scale_factor
        pdf_x1 = k_x1 * scale_factor
        pdf_y1 = k_y1 * scale_factor

        bx0 = ((pdf_x0 - px0) / sx) + ix0
        by0 = ((pdf_y0 - py0) / sy) + iy0
        bx1 = ((pdf_x1 - px0) / sx) + ix0
        by1 = ((pdf_y1 - py0) / sy) + iy0

        selected_strokes = []
        for idx, s in enumerate(strokes):
            if len(s) == 0: continue
            sx0, sy0 = float(s[:, 0].min()), float(s[:, 1].min())
            sx1, sy1 = float(s[:, 0].max()), float(s[:, 1].max())
            
            cx, cy = (sx0 + sx1) / 2, (sy0 + sy1) / 2
            
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                selected_strokes.append(idx)
            else:
                inter_x0 = max(bx0, sx0)
                inter_y0 = max(by0, sy0)
                inter_x1 = min(bx1, sx1)
                inter_y1 = min(by1, sy1)
                if inter_x1 > inter_x0 and inter_y1 > inter_y0:
                    inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
                    stroke_area = (sx1 - sx0) * (sy1 - sy0)
                    if inter_area / max(stroke_area, 1e-6) > 0.3:
                        selected_strokes.append(idx)

        if selected_strokes:
            bbox = band_bbox(strokes, selected_strokes)
            if not bbox: continue
            
            new_bands.append({
                "id": f"kraken_band_{uuid.uuid4().hex[:8]}",
                "stroke_ids": selected_strokes,
                "bbox": bbox,
                "polylines": [downsample_polyline(strokes[sid]) for sid in selected_strokes],
                "target_latex": "PENDING",
                "text": "PENDING",
                "type": "TEXT"
            })

    label_path = LABELS_DIR / _label_filename(key)
    existing = json.loads(label_path.read_text(encoding="utf-8")) if label_path.exists() else {"bands": [], "tex_blocks": [], "links": []}
    
    existing["bands"] = new_bands
    existing["links"] = []
    label_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    tex = c["tex"].read_text(errors="replace")
    blocks = segment_tex(tex)
    block_data = [{"id": b.id, "kind": b.kind, "start": b.start,
                   "end": b.end, "text": b.text} for b in blocks]
                   
    all_strokes_data = []
    for i, s in enumerate(strokes):
        if len(s) == 0: continue
        s_bbox = [float(s[:, 0].min()), float(s[:, 1].min()), float(s[:, 0].max()), float(s[:, 1].max())]
        pl = downsample_polyline(s)
        if pl:
            all_strokes_data.append({"id": i, "bbox": s_bbox, "polylines": [pl]})

    return jsonify({
        "bands": existing["bands"],
        "links": existing["links"],
        "tex_blocks": block_data,
        "page_size": _page_size(c["pdf"]),
        "ink_bbox": all_bbox(strokes),
        "pdf_ink_bbox": _pdf_ink_bbox(c["pdf"]),
        "n_strokes": len(strokes),
        "all_strokes": all_strokes_data,
        "pdf_texts": _pdf_text_spans(c["pdf"]),
    })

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
    app.run(host="127.0.0.1", port=5000, debug=True)