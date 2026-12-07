from pathlib import Path
import io
import json
import re
import sys
import subprocess
import tempfile
import hashlib
from flask import (Flask, jsonify, render_template, request,
                   send_file, abort)
import pymupdf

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
        if "lines" not in block: continue
        for line in block["lines"]:
            for span in line["spans"]:
                txt = span.get("text", "").strip()
                if not txt or len(txt) <= 1: 
                    continue
                
                if header_regex.search(txt):
                    continue
                    
                spans.append({
                    "id": f"txt_{idx}",
                    "text": txt,
                    "bbox": list(span["bbox"])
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
    import pymupdf
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    drawings = page.get_drawings()
    xs0, ys0, xs1, ys1 = [], [], [], []
    
    for d in drawings:
        r = pymupdf.Rect(d["rect"])
        if r.width > page.rect.width * 0.9 and r.height > page.rect.height * 0.9:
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
        if len(s) == 0: continue
        bbox = [float(s[:, 0].min()), float(s[:, 1].min()), float(s[:, 0].max()), float(s[:, 1].max())]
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
                    text=True, timeout=20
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

@app.route("/api/courses/<path:key>/labels", methods=["GET", "POST"])
def api_labels(key):
    p = LABELS_DIR / _label_filename(key)
    if request.method == "POST":
        p.write_text(json.dumps(request.get_json(), indent=2),
                     encoding="utf-8")
        return jsonify({"ok": True, "path": str(p)})
    if p.exists():
        return jsonify(json.loads(p.read_text(encoding="utf-8")))
    return jsonify(None)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)