from dataclasses import dataclass
from pathlib import Path
from typing import List
import re
import xml.etree.ElementTree as ET
import numpy as np # type: ignore

INKML_NS = "http://www.w3.org/2003/InkML"
_Q = lambda tag: f"{{{INKML_NS}}}{tag}"

def parse_inkml(path) -> List[np.ndarray]:
    """Return list of strokes, each an (N, 3) array [x, y, t]."""
    root = ET.parse(path).getroot()
    chans = ["x", "y", "t"]
    for tf in root.iter(_Q("traceFormat")):
        names = [(c.get("name") or "").lower() for c in tf.findall(_Q("channel"))]
        if names:
            chans = names
            break
    strokes = []
    for tr in root.iter(_Q("trace")):
        pts = _parse_trace(tr.text or "", chans)
        if len(pts):
            strokes.append(pts)
    return strokes

def _parse_trace(text: str, chans) -> np.ndarray:
    text = text.strip()
    if not text:
        return np.empty((0, 3))
    n = len(chans)
    if "," in text:
        chunks = [c.strip() for c in text.split(",") if c.strip()]
    else:
        toks = text.split()
        chunks = [" ".join(toks[i:i + n]) for i in range(0, len(toks), n)]
    pts = []
    for ch in chunks:
        vals = ch.split()
        if len(vals) < 2:
            continue
        try:
            nums = [float(v) for v in vals]
        except ValueError:
            continue
        rec = dict(zip(chans, nums))
        pts.append((rec.get("x", 0.0), rec.get("y", 0.0), rec.get("t", 0.0)))
    return np.asarray(pts, dtype=float)

def segment_strokes(strokes, mode="gap", target_n=10,
                    gap_factor=1.2, time_gap=1.5) -> List[List[int]]:
    if not strokes:
        return []
    info = []
    for idx, s in enumerate(strokes):
        if len(s) == 0:
            continue
        x0, y0 = float(s[:, 0].min()), float(s[:, 1].min())
        x1, y1 = float(s[:, 0].max()), float(s[:, 1].max())
        t0, t1 = float(s[:, 2].min()), float(s[:, 2].max())
        info.append(dict(idx=idx, bbox=(x0, y0, x1, y1), t0=t0, t1=t1,
                         cy=(y0 + y1) / 2, h=y1 - y0))
    if not info:
        return []
    info.sort(key=lambda r: (r["t0"], r["cy"]))

    if mode == "fixed":
        k = max(1, int(target_n))
        bands = [[] for _ in range(k)]
        for i, r in enumerate(info):
            bands[int(i * k / len(info))].append(r["idx"])
        return [b for b in bands if b]

    heights = sorted(r["h"] for r in info if r["h"] > 0)
    med_h = heights[len(heights) // 2] if heights else 1.0

    bands = [[info[0]["idx"]]]
    for k in range(1, len(info)):
        prev, cur = info[k - 1], info[k]
        t_gap = cur["t0"] - prev["t1"]
        y_gap = cur["bbox"][1] - prev["bbox"][3]  # cur.top - prev.bottom
        x_overlap = (min(cur["bbox"][2], prev["bbox"][2])
                     - max(cur["bbox"][0], prev["bbox"][0]))
        new_band = (
            t_gap > time_gap
            or (y_gap > gap_factor * med_h and x_overlap <= 0)
            or (y_gap > 3.0 * med_h)
        )
        if new_band:
            bands.append([cur["idx"]])
        else:
            bands[-1].append(cur["idx"])
    return bands

def band_bbox(strokes, stroke_ids):
    xs0, ys0, xs1, ys1 = [], [], [], []
    for i in stroke_ids:
        s = strokes[i]
        if len(s) == 0:
            continue
        xs0.append(float(s[:, 0].min()))
        ys0.append(float(s[:, 1].min()))
        xs1.append(float(s[:, 0].max()))
        ys1.append(float(s[:, 1].max()))
    if not xs0:
        return None
    return [min(xs0), min(ys0), max(xs1), max(ys1)]

def all_bbox(strokes):
    xs0, ys0, xs1, ys1 = [], [], [], []
    for s in strokes:
        if len(s) == 0:
            continue
        xs0.append(float(s[:, 0].min()))
        ys0.append(float(s[:, 1].min()))
        xs1.append(float(s[:, 0].max()))
        ys1.append(float(s[:, 1].max()))
    if not xs0:
        return None
    return [min(xs0), min(ys0), max(xs1), max(ys1)]

def downsample_polyline(stroke: np.ndarray, max_pts: int = 80):
    if len(stroke) == 0:
        return []
    if len(stroke) > max_pts:
        step = len(stroke) / max_pts
        idxs = [int(i * step) for i in range(max_pts)]
        idxs.append(len(stroke) - 1)
        stroke = stroke[idxs]
    return [[round(float(x)), round(float(y))] for x, y in stroke[:, :2]]

@dataclass
class TexBlock:
    id: str
    kind: str
    start: int
    end: int
    text: str

ENV_KINDS = {
    "tikzpicture": "tikz",
    "equation": "math", "equation*": "math",
    "align": "math", "align*": "math",
    "eqnarray": "math", "eqnarray*": "math",
    "gather": "math", "gather*": "math",
    "matrix": "math", "bmatrix": "math", "pmatrix": "math", "vmatrix": "math",
    "itemize": "list", "enumerate": "list", "description": "list",
    "figure": "figure", "figure*": "figure",
    "table": "table", "table*": "table", "tabular": "table",
}

def segment_tex(src: str) -> List[TexBlock]:
    src = re.sub(r"(?<!\\)%.*$", "", src, flags=re.MULTILINE)
    
    blocks = []
    
    doc_start = src.find("\\begin{document}")
    if doc_start >= 0:
        src = src[doc_start + len("\\begin{document}"):]
    doc_end = src.find("\\end{document}")
    if doc_end >= 0:
        src = src[:doc_end]

    i, n = 0, len(src)
    TRANSPARENT_ENVS = {"document", "center", "flushleft", "flushright", "minipage"}

    def emit(kind, start, end):
        text = src[start:end].strip()
        
        if text.startswith("\\section") or text.startswith("\\subsection") or text.startswith("\\title"):
            return
            
        cleaned = text
        for cmd in [r"\\vspace\{[^}]*\}", r"\\hrule", r"\\vfill", r"\\newpage", r"\\clearpage", r"\\noindent"]:
            cleaned = re.sub(cmd, "", cleaned)
        
        if not cleaned.strip() or cleaned.strip() in ["{", "}"]:
            return
            
        if text:
            blocks.append(TexBlock(id=f"blk_{len(blocks):03d}", kind=kind,
                                   start=start, end=end, text=text))

    while i < n:
        if src[i].isspace():
            i += 1
            continue

        m_resize = re.match(r"\\resizebox\s*\{[^}]*\}\s*\{[^}]*\}\s*\{", src[i:])
        if m_resize:
            tk_start = src.find("\\begin{tikzpicture}", i)
            if tk_start >= 0 and tk_start < i + 500:
                tk_end_tag = "\\end{tikzpicture}"
                tk_end = src.find(tk_end_tag, tk_start)
                if tk_end >= 0:
                    end = tk_end + len(tk_end_tag)
                    while end < n and src[end].isspace(): end += 1
                    if end < n and src[end] == "}": end += 1
                    
                    emit("tikz", i, end)
                    i = end
                    continue
            
            i += len(m_resize.group(0))
            continue

        m_begin = re.match(r"\\begin\{([a-zA-Z*]+)\}", src[i:])
        if m_begin:
            env = m_begin.group(1)
            if env in TRANSPARENT_ENVS:
                i += len(m_begin.group(0))
                continue
            end_tag = f"\\end{{{env}}}"
            j = src.find(end_tag, i)
            if j >= 0:
                end = j + len(end_tag)
                emit(ENV_KINDS.get(env, "other"), i, end)
                i = end
                continue

        m_end = re.match(r"\\end\{([a-zA-Z*]+)\}", src[i:])
        if m_end:
            i += len(m_end.group(0))
            continue
        
        m_sec = re.match(r"\\(section|subsection|subsubsection|title|maketitle|vspace|hrule)\*?(\{.*?\})?", src[i:], re.DOTALL)
        if m_sec:
            i += len(m_sec.group(0))
            continue

        if src.startswith("\\[", i):
            j = src.find("\\]", i + 2)
            if j >= 0:
                emit("math", i, j + 2)
                i = j + 2
                continue

        if src.startswith("$$", i):
            j = src.find("$$", i + 2)
            if j >= 0:
                emit("math", i, j + 2)
                i = j + 2
                continue

        if src[i] == "$" and (i == 0 or src[i - 1] != "\\"):
            j = i + 1
            while j < n and (src[j] != "$" or src[j - 1] == "\\"):
                j += 1
            if j < n:
                emit("math", i, j + 1)
                i = j + 1
                continue

        j = i
        while j < n:
            if src[j] == "\n" and j + 1 < n and src[j + 1] == "\n":
                j += 1
                break
            if j > i and (
                src.startswith("\\begin{", j)
                or src.startswith("\\end{", j)
                or src.startswith("\\[", j)
                or src.startswith("$$", j)
                or src.startswith("\\resizebox", j)
                or src.startswith("\\section", j)
                or src.startswith("\\subsection", j)
                or src.startswith("\\vspace", j)
                or src.startswith("\\hrule", j)
                or (src[j] == "$" and src[j - 1] != "\\")
            ):
                break
            j += 1
            
        if src[i:j].strip():
            emit("text", i, j)
            
        i = max(j, i + 1)

    return blocks