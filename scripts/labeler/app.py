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
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from segmenter import (parse_inkml, segment_tex, segment_strokes,
                       band_bbox, all_bbox, downsample_polyline)

LABELS_DIR = HERE / "labels"
LABELS_DIR.mkdir(exist_ok=True)
SUMMARY_FALLBACK_DPI = 150

def _valid_gpt_mask_polygons(polygons):
    if polygons is None:
        return True
    if not isinstance(polygons, list) or len(polygons) > 32:
        return False
    for polygon in polygons:
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= 5000:
            return False
        for point in polygon:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
            ):
                return False
    return True

def _apply_gpt_crop_mask(image, band, ink_bbox, pdf_ink_bbox, pixmap):
    include_polygons = band.get("gpt_include_polygons") or []
    exclude_polygons = band.get("gpt_exclude_polygons") or []
    if not include_polygons and not exclude_polygons:
        return image

    mask = Image.new("L", image.size, 0 if include_polygons else 255)
    mask_draw = ImageDraw.Draw(mask)
    ix0, iy0, ix1, iy1 = ink_bbox
    px0, py0, px1, py1 = pdf_ink_bbox
    sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
    sy = (py1 - py0) / max(iy1 - iy0, 1e-6)
    scale_x = pixmap.xres / 72
    scale_y = pixmap.yres / 72

    def draw_polygons(polygons, fill):
        for polygon in polygons:
            points = []
            for x, y in polygon:
                pdf_x = (x - ix0) * sx + px0
                pdf_y = (y - iy0) * sy + py0
                points.append((
                    round(pdf_x * scale_x - pixmap.x),
                    round(pdf_y * scale_y - pixmap.y),
                ))
            mask_draw.polygon(points, fill=fill)

    draw_polygons(include_polygons, 255)
    draw_polygons(exclude_polygons, 0)
    return Image.composite(
        image,
        Image.new("RGB", image.size, "white"),
        mask,
    )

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
        children = band.get("contained_band_ids") or band.get("children")
        container_id = band.get("container_band_id")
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
        if container_id:
            summary_band["par"] = container_id
        for source_key, summary_key in (("target_latex", "tex"), ("text", "txt")):
            value = band.get(source_key)
            if value and value != "PENDING":
                summary_band[summary_key] = str(value)[:40]
        for source_key, summary_key in (
            ("gpt_include_polygons", "gmi"),
            ("gpt_exclude_polygons", "gme"),
        ):
            polygons = band.get(source_key)
            if polygons:
                summary_band[summary_key] = polygons
        crop_bbox = band.get("gpt_crop_bbox")
        if crop_bbox:
            summary_band["gcb"] = crop_bbox
        if band.get("target_tex_block_id"):
            summary_band["tex_id"] = band["target_tex_block_id"]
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

def _write_band_summary(label_path, bands):
    summary = _make_band_summary(label_path.stem, bands)
    summary_path = label_path.with_name(f"{label_path.stem}_summary.json")
    summary_json = json.dumps(summary, separators=(",", ":"), ensure_ascii=False)
    summary_path.write_text(summary_json, encoding="utf-8")
    return summary_path, summary_path.stat().st_size

def _annotate_band_containment(bands):
    for band in bands:
        band.pop("container_band_id", None)
        band.pop("contained_band_ids", None)

    parent_by_id = {}
    for child in bands:
        child_bbox = child.get("bbox")
        if (
            not isinstance(child_bbox, list)
            or len(child_bbox) != 4
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in child_bbox)
            or child_bbox[2] <= child_bbox[0]
            or child_bbox[3] <= child_bbox[1]
        ):
            continue
        child_area = (child_bbox[2] - child_bbox[0]) * (child_bbox[3] - child_bbox[1])
        possible_parents = []
        for parent in bands:
            if parent["id"] == child["id"]:
                continue
            parent_bbox = parent.get("bbox")
            if (
                not isinstance(parent_bbox, list)
                or len(parent_bbox) != 4
                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in parent_bbox)
                or parent_bbox[2] <= parent_bbox[0]
                or parent_bbox[3] <= parent_bbox[1]
            ):
                continue
            parent_area = (parent_bbox[2] - parent_bbox[0]) * (parent_bbox[3] - parent_bbox[1])
            if (
                parent_area > child_area
                and parent_bbox[0] <= child_bbox[0]
                and parent_bbox[1] <= child_bbox[1]
                and parent_bbox[2] >= child_bbox[2]
                and parent_bbox[3] >= child_bbox[3]
            ):
                possible_parents.append((parent_area, parent["id"]))
        if possible_parents:
            parent_by_id[child["id"]] = min(possible_parents)[1]

    bands_by_id = {band["id"]: band for band in bands}
    for child_id, parent_id in parent_by_id.items():
        bands_by_id[child_id]["container_band_id"] = parent_id
        parent = bands_by_id[parent_id]
        parent.setdefault("contained_band_ids", []).append(child_id)
    return parent_by_id

def _collapse_gpt_context_bands(bands):
    parent_by_id = _annotate_band_containment(bands)

    context_ids_by_root = {}
    for child_id, parent_id in parent_by_id.items():
        root_id = parent_id
        while root_id in parent_by_id:
            root_id = parent_by_id[root_id]
        context_ids_by_root.setdefault(root_id, []).append(child_id)

    matchable_bands = [
        band for band in bands
        if band["id"] not in parent_by_id
    ]
    return matchable_bands, context_ids_by_root

def _valid_tikz_fragment(value, *, require_picture=False, require_node=False):
    if not isinstance(value, str) or not value.strip():
        return False

    uncommented = []
    index = 0
    while index < len(value):
        if value[index] == "\\" and index + 1 < len(value):
            uncommented.extend(value[index:index + 2])
            index += 2
        elif value[index] == "%":
            while index < len(value) and value[index] != "\n":
                index += 1
        else:
            uncommented.append(value[index])
            index += 1
    source = "".join(uncommented).strip()
    if require_picture and (
        not re.search(r"\\begin\s*\{tikzpicture\}", source)
        or not re.search(r"\\end\s*\{tikzpicture\}", source)
    ):
        return False
    if require_node and (
        not re.search(r"\\node\b", source)
        or not source.rstrip().endswith(";")
    ):
        return False

    brace_depth = 0
    bracket_depth = 0
    escaped = False
    for char in source:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
        elif char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
            if brace_depth < 0:
                return False
        elif char == "[":
            bracket_depth += 1
        elif char == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                return False
    if brace_depth or bracket_depth or escaped:
        return False

    environments = []
    for match in re.finditer(r"\\(begin|end)\s*\{([^{}]+)\}", source):
        command, name = match.groups()
        if command == "begin":
            environments.append(name)
        elif not environments or environments.pop() != name:
            return False
    return not environments

def _skip_tikz_group(source, start, opening, closing):
    if start >= len(source) or source[start] != opening:
        return None

    depth = 0
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    return None

def _tikz_node_body_span(source, command_end):
    index = command_end

    def skip_space(position):
        while position < len(source) and source[position].isspace():
            position += 1
        return position

    index = skip_space(index)
    if index < len(source) and source[index] == "[":
        index = _skip_tikz_group(source, index, "[", "]")
        if index is None:
            return None, None
        index = skip_space(index)

    node_name = None
    if index < len(source) and source[index] == "(":
        end = _skip_tikz_group(source, index, "(", ")")
        if end is None:
            return None, None
        node_name = source[index + 1:end - 1].strip()
        index = skip_space(end)

    if source.startswith("at", index) and (
        index + 2 == len(source) or source[index + 2].isspace()
    ):
        index = skip_space(index + 2)
        if index < len(source) and source[index] == "(":
            end = _skip_tikz_group(source, index, "(", ")")
            if end is None:
                return node_name, None
            index = skip_space(end)

    if index >= len(source) or source[index] != "{":
        return node_name, None
    end = _skip_tikz_group(source, index, "{", "}")
    if end is None:
        return node_name, None
    return node_name, (index + 1, end - 1)

def _tikz_node_parts(source):
    match = re.search(r"\\node\b", source)
    if not match:
        return None, None
    node_name, body_span = _tikz_node_body_span(source, match.end())
    if body_span is None:
        return node_name, None
    return node_name, source[body_span[0]:body_span[1]]

def _tikz_node_spans(source):
    node_spans = []
    search_from = 0
    pattern = re.compile(r"(?<![A-Za-z])(?:\\)?node(?=\s*(?:\[|\(|\{|at\b))")
    while True:
        match = pattern.search(source, search_from)
        if match is None:
            break
        node_name, body_span = _tikz_node_body_span(source, match.end())
        if body_span is not None:
            node_spans.append((node_name, body_span))
            search_from = body_span[1] + 1
        else:
            search_from = match.end()
    return node_spans

def _is_symbol_only_tikz_node_body(body):
    value = body.strip()
    while True:
        if value.startswith(r"\(") and value.endswith(r"\)"):
            value = value[2:-2].strip()
            continue
        if value.startswith("(") and _skip_tikz_group(
            value,
            0,
            "(",
            ")",
        ) == len(value):
            value = value[1:-1].strip()
            continue
        break
    return value in {
        "+",
        "-",
        "−",
        "=",
        "×",
        "·",
        "÷",
        "⊕",
        "→",
        "←",
        "↔",
        r"\rightarrow",
        r"\to",
        r"\oplus",
        r"\cdot",
        r"\times",
        r"\sum",
        r"\neq",
        "<",
        ">",
        "≤",
        "≥",
    }

def _empty_tikz_node_text(source):
    node_body_spans = [
        body_span
        for _, body_span in _tikz_node_spans(source)
        if not _is_symbol_only_tikz_node_body(
            source[body_span[0]:body_span[1]]
        )
    ]

    result = source
    for start, end in sorted(node_body_spans, reverse=True):
        result = result[:start] + result[end:]
    return result

def _normalize_tikz_coordinates(code, scale):
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
    ):
        raise ValueError("scale must be a finite number")

    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    coordinate_pattern = re.compile(
        rf"(?P<prefix>\bat\b|--|\+\+)"
        rf"(?P<space>\s*)\("
        rf"(?P<before_x>\s*)(?P<x>{number})"
        rf"(?P<between>\s*,\s*)(?P<y>{number})"
        rf"(?P<after_y>\s*)\)"
    )

    def skip_space(index):
        while index < len(code) and code[index].isspace():
            index += 1
        return index

    coordinate_matches = {}
    node_pattern = re.compile(
        r"(?<![A-Za-z])(?:\\)?node(?=\s*(?:\[|\(|\{|at\b))"
    )
    for node_match in node_pattern.finditer(code):
        index = skip_space(node_match.end())
        if index < len(code) and code[index] == "[":
            index = _skip_tikz_group(code, index, "[", "]")
            if index is None:
                continue
            index = skip_space(index)
        if index < len(code) and code[index] == "(":
            index = _skip_tikz_group(code, index, "(", ")")
            if index is None:
                continue
            index = skip_space(index)
        if not (
            code.startswith("at", index)
            and (index + 2 == len(code) or code[index + 2].isspace())
        ):
            continue
        coordinate_start = skip_space(index + 2)
        coordinate_end = _skip_tikz_group(
            code,
            coordinate_start,
            "(",
            ")",
        )
        if coordinate_end is None:
            continue
        match = coordinate_pattern.fullmatch(code[index:coordinate_end])
        if match:
            coordinate_matches[match.span(0)[0] + index] = match

    masked_chars = list(code)
    for _, body_span in _tikz_node_spans(code):
        start, end = body_span
        masked_chars[start:end] = [" "] * (end - start)
    masked_code = "".join(masked_chars)
    for coordinate_command in re.finditer(
        r"\\coordinate\b[^;]*;",
        masked_code,
        flags=re.DOTALL,
    ):
        for match in coordinate_pattern.finditer(
            masked_code,
            coordinate_command.start(),
            coordinate_command.end(),
        ):
            if match.group("prefix") == "at":
                coordinate_matches[match.start()] = match

    path_command_pattern = re.compile(
        r"\\(?:draw|path)\b[^;]*;",
        flags=re.DOTALL,
    )
    for path_command in path_command_pattern.finditer(masked_code):
        for match in coordinate_pattern.finditer(
            masked_code,
            path_command.start(),
            path_command.end(),
        ):
            if match.group("prefix") in {"--", "++"}:
                coordinate_matches[match.start()] = match

    def scale_coordinate(match):
        x = float(match.group("x")) * scale
        y = float(match.group("y")) * scale
        return (
            match.group("prefix")
            + match.group("space")
            + "("
            + match.group("before_x")
            + format(x, ".12g")
            + match.group("between")
            + format(y, ".12g")
            + match.group("after_y")
            + ")"
        )

    result = code
    for start, match in sorted(coordinate_matches.items(), reverse=True):
        end = start + len(match.group(0))
        result = result[:start] + scale_coordinate(match) + result[end:]
    return result

def _tikzpicture_option_list(source):
    match = re.search(r"\\begin\s*\{tikzpicture\}", source)
    if not match:
        return None
    index = match.end()
    while index < len(source) and source[index].isspace():
        index += 1
    if index >= len(source) or source[index] != "[":
        return None
    end = _skip_tikz_group(source, index, "[", "]")
    return source[index:end] if end is not None else None

def _tikz_node_literals(source):
    return [
        node_text
        for _, node_text in _tikz_node_entries(source)
        if node_text
    ]

def _tikz_node_entries(source):
    return [
        (node_name, source[body_span[0]:body_span[1]])
        for node_name, body_span in _tikz_node_spans(source)
    ]

def _tikz_node_commands(source):
    node_commands = []
    search_from = 0
    pattern = re.compile(r"(?<![A-Za-z])(?:\\)?node(?=\s*(?:\[|\(|\{|at\b))")
    while True:
        match = pattern.search(source, search_from)
        if match is None:
            break
        node_name, body_span = _tikz_node_body_span(source, match.end())
        if body_span is None:
            search_from = match.end()
            continue
        command_end = body_span[1] + 1
        while command_end < len(source) and source[command_end].isspace():
            command_end += 1
        if command_end < len(source) and source[command_end] == ";":
            command_end += 1
        node_commands.append({
            "index": len(node_commands),
            "node_name": node_name,
            "literal_text": source[body_span[0]:body_span[1]],
            "command": source[match.start():command_end].strip(),
        })
        search_from = body_span[1] + 1
    return node_commands

def _normalize_tikz_literal(value):
    value = value.casefold()
    value = value.replace("\\\\", " ")
    value = value.replace("\\%", "%")
    value = value.replace("\\(", " ").replace("\\)", " ")
    value = value.replace("\\[", " ").replace("\\]", " ")
    value = value.replace("\\{", "{").replace("\\}", "}")
    value = value.replace("\\$", " ").replace("$", " ")
    value = re.sub(
        r"\\(?:text|mathrm|mathbf|mathit)\s*\{([^{}]*)\}",
        r"\1",
        value,
    )
    for pattern, replacement in (
        (r"\\qquad\b", " "),
        (r"\\quad\b", " "),
        (r"\\enspace\b", " "),
        (r"\\,", " "),
        (r"\\;", " "),
        (r"\\:", " "),
        (r"\\!", " "),
        (r"\\(?:left|right)\b", ""),
        (r"\\longleftrightarrow\b", "↔"),
        (r"\\leftrightarrow\b", "↔"),
        (r"\\longrightarrow\b", "→"),
        (r"\\rightarrow\b", "→"),
        (r"\\leftarrow\b", "←"),
        (r"\\to\b", "→"),
        (r"\\gets\b", "←"),
        (r"\\mapsto\b", "↦"),
        (r"\\oplus\b", "⊕"),
        (r"\\neq\b", "≠"),
        (r"\\cdot\b", "·"),
        (r"\\sum\b", "∑"),
        (r"\\times\b", "×"),
    ):
        value = re.sub(pattern, replacement, value)
    return re.sub(r"\s+", " ", value).strip()

def _tikz_literal_occurs_in_text(text, literal):
    if not text or not literal or literal not in text:
        return False
    if re.fullmatch(r"[\w]+", literal, flags=re.UNICODE):
        return re.search(
            rf"(?<!\w){re.escape(literal)}(?!\w)",
            text,
            flags=re.UNICODE,
        ) is not None
    return True

def _match_tikz_child_text(child_text, node_commands):
    normalized_child = (
        _normalize_tikz_literal(child_text)
        if isinstance(child_text, str)
        else ""
    )
    if not normalized_child:
        return {
            "status": "no_text",
            "reason": "No child text was available for source-node matching.",
            "candidate_indices": [],
            "score": None,
        }

    normalized_nodes = [
        _normalize_tikz_literal(node["literal_text"])
        for node in node_commands
    ]
    exact_indices = [
        index for index, literal in enumerate(normalized_nodes)
        if literal and literal == normalized_child
    ]
    if len(exact_indices) == 1:
        index = exact_indices[0]
        return {
            "status": "matched",
            "reason": None,
            "candidate_indices": exact_indices,
            "node_index": index,
            "command": node_commands[index]["command"],
            "score": 1.0,
            "method": "exact",
        }
    if exact_indices:
        return {
            "status": "ambiguous",
            "reason": "The child text exactly matches multiple source nodes.",
            "candidate_indices": exact_indices,
            "score": 1.0,
        }

    contained_indices = [
        index for index, literal in enumerate(normalized_nodes)
        if _tikz_literal_occurs_in_text(normalized_child, literal)
    ]
    distinct_contained_literals = {
        normalized_nodes[index] for index in contained_indices
    }
    if len(distinct_contained_literals) > 1:
        return {
            "status": "multi_node",
            "reason": "The child text spans multiple distinct source nodes.",
            "candidate_indices": contained_indices,
            "score": None,
        }
    if len(contained_indices) == 1:
        index = contained_indices[0]
        return {
            "status": "matched",
            "reason": None,
            "candidate_indices": contained_indices,
            "node_index": index,
            "command": node_commands[index]["command"],
            "score": difflib.SequenceMatcher(
                None,
                normalized_child,
                normalized_nodes[index],
            ).ratio(),
            "method": "source_literal_in_child",
        }
    if contained_indices:
        return {
            "status": "ambiguous",
            "reason": "The child text matches repeated source-node literals.",
            "candidate_indices": contained_indices,
            "score": None,
        }

    if len(normalized_child) < 3:
        return {
            "status": "no_match",
            "reason": "The child text is too short for a reliable fuzzy match.",
            "candidate_indices": [],
            "score": None,
        }
    scored_nodes = [
        (
            difflib.SequenceMatcher(None, normalized_child, literal).ratio(),
            index,
        )
        for index, literal in enumerate(normalized_nodes)
        if literal
    ]
    if not scored_nodes:
        return {
            "status": "no_match",
            "reason": "The source block contains no parseable node text.",
            "candidate_indices": [],
            "score": None,
        }
    best_score = max(score for score, _ in scored_nodes)
    best_indices = [
        index for score, index in scored_nodes
        if score >= 0.7 and best_score - score <= 0.03
    ]
    if not best_indices:
        return {
            "status": "no_match",
            "reason": (
                "The child text does not sufficiently match any source-node text "
                f"(best similarity {best_score:.3f})."
            ),
            "candidate_indices": [],
            "score": best_score,
        }
    if len(best_indices) > 1:
        return {
            "status": "ambiguous",
            "reason": "Multiple source nodes have similarly strong text matches.",
            "candidate_indices": best_indices,
            "score": best_score,
        }
    index = best_indices[0]
    return {
        "status": "matched",
        "reason": None,
        "candidate_indices": best_indices,
        "node_index": index,
        "command": node_commands[index]["command"],
        "score": best_score,
        "method": "fuzzy",
    }

def _resolve_spatially_ordered_unnamed_matches(
    child_matches,
    child_centers,
    node_commands,
):
    ambiguous_groups = {}
    for child_id, match in child_matches.items():
        if match.get("status") != "ambiguous":
            continue
        candidate_indices = tuple(match.get("candidate_indices", []))
        if len(candidate_indices) < 2:
            continue
        candidate_nodes = [node_commands[index] for index in candidate_indices]
        normalized_literals = {
            _normalize_tikz_literal(node["literal_text"])
            for node in candidate_nodes
        }
        if (
            len(normalized_literals) == 1
            and all(node["node_name"] is None for node in candidate_nodes)
        ):
            ambiguous_groups.setdefault(candidate_indices, []).append(child_id)

    for candidate_indices, child_ids in ambiguous_groups.items():
        if (
            len(child_ids) != len(candidate_indices)
            or any(child_id not in child_centers for child_id in child_ids)
        ):
            continue
        ordered_children = sorted(
            child_ids,
            key=lambda child_id: (
                child_centers[child_id][1],
                child_centers[child_id][0],
            ),
        )
        for child_id, node_index in zip(
            ordered_children,
            sorted(candidate_indices),
        ):
            node = node_commands[node_index]
            child_matches[child_id].update({
                "status": "matched",
                "reason": None,
                "node_index": node_index,
                "command": node["command"],
                "score": 1.0,
                "method": "spatial_order",
            })
    return child_matches

def _resolve_child_node_assignments(
    child_matches,
    child_centers,
    node_commands,
    prior_source_assignments=None,
):
    prior_source_assignments = prior_source_assignments or {}
    for match in child_matches.values():
        if match.get("status") != "ambiguous":
            continue
        available_indices = [
            index for index in match.get("candidate_indices", [])
            if index not in prior_source_assignments
        ]
        if len(available_indices) == 1:
            node_index = available_indices[0]
            node = node_commands[node_index]
            match.update({
                "status": "matched",
                "reason": None,
                "node_index": node_index,
                "command": node["command"],
                "method": "remaining_unassigned_source_node",
                "score": 1.0,
            })

    _resolve_spatially_ordered_unnamed_matches(
        child_matches,
        child_centers,
        node_commands,
    )
    assigned_child_ids_by_node = {}
    for child_id, match in child_matches.items():
        if match.get("status") == "matched":
            assigned_child_ids_by_node.setdefault(
                match["node_index"],
                [],
            ).append(child_id)
    for node_index, child_ids in assigned_child_ids_by_node.items():
        prior_child_ids = prior_source_assignments.get(node_index, [])
        if prior_child_ids:
            for child_id in child_ids:
                child_matches[child_id].update({
                    "status": "conflict",
                    "reason": (
                        "The matched source node is already assigned to "
                        + ", ".join(sorted(set(prior_child_ids)))
                        + "."
                    ),
                })
        elif len(child_ids) > 1:
            conflict_reason = (
                "Multiple child bands map to the same source node: "
                + ", ".join(sorted(child_ids))
                + "."
            )
            for child_id in child_ids:
                child_matches[child_id].update({
                    "status": "conflict",
                    "reason": conflict_reason,
                })
    return child_matches

def _child_centers(child_ids, bands_by_id):
    centers = {}
    for child_id in child_ids:
        band = bands_by_id.get(child_id)
        bbox = band.get("bbox") if band else None
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        centers[child_id] = (
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2,
        )
    return centers

def _child_target_result(band, accepted=False, snippet=None, tex_block_id=None):
    if accepted:
        return snippet.strip(), tex_block_id, False
    previous_target = band.get("target_latex")
    if previous_target not in (None, "", "PENDING"):
        return previous_target, band.get("target_tex_block_id"), True
    return "PENDING", None, False

def _child_literal_texts(child_snippets, bands_by_id, source_tex=""):
    literals = []
    node_names = {"mel", "pas", "mod2", "official", "exam"}

    def add_literal(value):
        normalized = re.sub(r"\s+", " ", value).strip().casefold()
        if len(normalized) >= 3 and normalized not in literals:
            literals.append(normalized)
        words = re.findall(r"(?u)\b[^\W\d_][\w'-]{3,}\b", normalized)
        for word in words:
            if word not in node_names and word not in literals:
                literals.append(word)

    for child_id, snippet in child_snippets.items():
        band_text = bands_by_id.get(child_id, {}).get("text")
        if isinstance(band_text, str) and band_text.strip().casefold() != "pending":
            add_literal(band_text)
        _, node_text = _tikz_node_parts(snippet) if isinstance(snippet, str) else (None, None)
        if node_text:
            node_text = re.sub(r"\\[A-Za-z@]+\*?", " ", node_text)
            node_text = node_text.replace(r"\\", " ")
            add_literal(node_text)
        if len(literals) >= 24:
            break
    for node_text in _tikz_node_literals(source_tex):
        node_text = re.sub(r"\\[A-Za-z@]+\*?", " ", node_text)
        node_text = node_text.replace(r"\\", " ")
        add_literal(node_text)
        if len(literals) >= 24:
            break
    return literals[:24]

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
\usetikzlibrary{positioning, trees, arrows.meta, decorations.pathreplacing, calc, patterns, shapes.geometric, matrix}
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
    _annotate_band_containment(new_bands)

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
    if not app.config.get("SUMMARY_ONLY", False):
        label_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    _, summary_json_bytes = _write_band_summary(label_path, new_bands)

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
    only_unmatched = data.get("only_unmatched") is True
    requested_unmatched_ids = data.get("unmatched_band_ids")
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
    if only_unmatched and (
        not isinstance(requested_unmatched_ids, list)
        or not requested_unmatched_ids
        or any(
            not isinstance(band_id, str) or band_id not in band_ids
            for band_id in requested_unmatched_ids
        )
        or len(set(requested_unmatched_ids)) != len(requested_unmatched_ids)
    ):
        return jsonify({
            "error": "unmatched_band_ids must contain unique active band IDs."
        }), 400
    unmatched_band_ids = set(requested_unmatched_ids or [])

    existing_links = data.get("links", [])
    if not isinstance(existing_links, list):
        existing_links = []
    existing_link_pairs = set()
    existing_link_blocks_by_band = {}
    for link in existing_links:
        if not isinstance(link, dict):
            continue
        review_status = link.get("review_status")
        if review_status not in ("needs_review", "accepted", "rejected"):
            review_status = (
                "needs_review"
                if link.get("type") in ("GPT", "AI")
                else "accepted"
            )
        if review_status == "rejected":
            continue
        linked_band_ids = link.get("band_ids")
        if not isinstance(linked_band_ids, list) or not linked_band_ids:
            linked_band_ids = [link.get("band_id")]
        linked_tex_ids = link.get("tex_block_ids")
        if not isinstance(linked_tex_ids, list) or not linked_tex_ids:
            linked_tex_ids = [link.get("block_id")]
        for linked_band_id in linked_band_ids:
            if not isinstance(linked_band_id, str):
                continue
            for linked_tex_id in linked_tex_ids:
                if isinstance(linked_tex_id, str):
                    existing_link_pairs.add((linked_band_id, linked_tex_id))
                    existing_link_blocks_by_band.setdefault(
                        linked_band_id,
                        set(),
                    ).add(linked_tex_id)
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
        for mask_key in ("gpt_include_polygons", "gpt_exclude_polygons"):
            if not _valid_gpt_mask_polygons(band.get(mask_key)):
                return jsonify({
                    "error": f"Band {band.get('id')} has invalid {mask_key}."
                }), 400
        crop_bbox = band.get("gpt_crop_bbox")
        if crop_bbox is not None and (
            not isinstance(crop_bbox, list)
            or len(crop_bbox) != 4
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in crop_bbox)
            or crop_bbox[2] <= crop_bbox[0]
            or crop_bbox[3] <= crop_bbox[1]
        ):
            return jsonify({
                "error": f"Band {band.get('id')} has an invalid GPT crop bounding box."
            }), 400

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
    matchable_bands, context_band_ids = _collapse_gpt_context_bands(active_bands)
    bands_by_id = {band["id"]: band for band in active_bands}
    contained_band_ids_by_parent = {}
    position_band_ids_by_parent = {}
    for band in active_bands:
        parent_id = band["id"]
        position_band_ids_by_parent[parent_id] = (
            list(context_band_ids.get(parent_id, []))
            if only_unmatched
            else list(band.get("contained_band_ids") or [])
        )
        if only_unmatched:
            contained_band_ids_by_parent[parent_id] = [
                child_id
                for child_id in context_band_ids.get(parent_id, [])
                if child_id in unmatched_band_ids
            ]
        else:
            contained_band_ids_by_parent[parent_id] = list(
                band.get("contained_band_ids") or []
            )
    tex_blocks_by_id = {block["id"]: block for block in tex_blocks}
    child_image_mapping_by_parent = {
        parent_id: [
            {"image_label": str(index), "band_id": child_id}
            for index, child_id in enumerate(child_ids, start=1)
            if child_id in bands_by_id
        ]
        for parent_id, child_ids in contained_band_ids_by_parent.items()
    }
    bands_to_process = [
        band
        for band in matchable_bands
        if not only_unmatched
        or band["id"] in unmatched_band_ids
        or contained_band_ids_by_parent.get(band["id"])
    ]
    ordered_bands = sorted(
        bands_to_process,
        key=lambda band: (band["bbox"][1] + band["bbox"][3]) / 2,
    )
    candidates_by_band = {}
    candidate_ids_by_band = {}
    pinned_block_by_band = {}
    for index, band in enumerate(ordered_bands):
        matching = [
            block for block in tex_blocks
            if block["kind"] in kind_map.get(band.get("region_kind"), set())
        ]
        if not matching:
            matching = tex_blocks
        if context_band_ids.get(band["id"]):
            tikz_candidates = [block for block in matching if block["kind"] == "tikz"]
            if tikz_candidates:
                matching = tikz_candidates
        if only_unmatched and band["id"] not in unmatched_band_ids:
            pinned_block_ids = []
            existing_target_id = band.get("target_tex_block_id")
            if (
                isinstance(existing_target_id, str)
                and band.get("target_latex") not in (None, "", "PENDING")
            ):
                pinned_block_ids.append(existing_target_id)
            pinned_block_ids.extend(sorted(
                existing_link_blocks_by_band.get(band["id"], set())
            ))
            for pinned_block_id in pinned_block_ids:
                pinned_block = tex_blocks_by_id.get(pinned_block_id)
                if pinned_block and pinned_block.get("kind") == "tikz":
                    matching = [pinned_block]
                    pinned_block_by_band[band["id"]] = pinned_block_id
                    break
        if len(matching) > 8:
            expected = round(
                index / max(len(ordered_bands) - 1, 1) * (len(matching) - 1)
            )
            start = max(0, min(len(matching) - 8, expected - 3))
            matching = matching[start:start + 8]
        candidates_by_band[band["id"]] = matching
        candidate_ids_by_band[band["id"]] = {block["id"] for block in matching}

    def make_crop(band):
        crop_bbox = band.get("gpt_crop_bbox") or band["bbox"]
        bx0, by0, bx1, by1 = crop_bbox
        included_points = [
            point
            for polygon in band.get("gpt_include_polygons") or []
            for point in polygon
        ]
        if included_points and not band.get("gpt_crop_bbox"):
            bx0 = min(bx0, *(point[0] for point in included_points))
            by0 = min(by0, *(point[1] for point in included_points))
            bx1 = max(bx1, *(point[0] for point in included_points))
            by1 = max(by1, *(point[1] for point in included_points))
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
        image = _apply_gpt_crop_mask(
            image,
            band,
            ink_bbox,
            pdf_ink_bbox,
            pixmap,
        )
        draw = ImageDraw.Draw(image)
        draw.rectangle((1, 1, image.width - 2, image.height - 2), outline="#dc2626", width=4)
        draw.text((8, 8), str(band["id"]), fill="#dc2626", stroke_width=2, stroke_fill="white")
        for child_mapping in child_image_mapping_by_parent.get(band["id"], []):
            child_id = child_mapping["band_id"]
            child = bands_by_id.get(child_id)
            if not child:
                continue
            cx0, cy0, cx1, cy1 = child["bbox"]
            child_pdf_x0, child_pdf_y0 = (cx0 - ix0) * sx + px0, (cy0 - iy0) * sy + py0
            child_pdf_x1, child_pdf_y1 = (cx1 - ix0) * sx + px0, (cy1 - iy0) * sy + py0
            scale = 200 / 72
            child_rect = (
                (child_pdf_x0 - crop.x0) * scale,
                (child_pdf_y0 - crop.y0) * scale,
                (child_pdf_x1 - crop.x0) * scale,
                (child_pdf_y1 - crop.y0) * scale,
            )
            draw.rectangle(child_rect, outline="#16a34a", width=3)
            draw.text(
                (child_rect[0] + 2, child_rect[1] + 2),
                child_mapping["image_label"],
                fill="#15803d",
                stroke_width=2,
                stroke_fill="white",
            )
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=85)
        return base64.b64encode(encoded.getvalue()).decode("ascii")

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    allowed_band_ids = {band["id"] for band in ordered_bands}
    new_links = []
    targets = []
    decomposition_warnings = []
    decomposition_diagnostics = []
    raw_response_path = (
        LABELS_DIR / _label_filename(key)
    ).with_name(f"{Path(_label_filename(key)).stem}_gpt_decomp_raw.json")
    raw_responses = []
    seen_links = set()
    for batch_start in range(0, len(ordered_bands), 4):
        batch = ordered_bands[batch_start:batch_start + 4]
        descriptions = []
        content = []
        for band in batch:
            band_candidates = candidates_by_band[band["id"]]
            context_ids = contained_band_ids_by_parent.get(band["id"], [])
            contained_ids = contained_band_ids_by_parent.get(band["id"], [])
            children_for_prompt = [
                {
                    "band_id": child_mapping["band_id"],
                    "region_kind": bands_by_id[child_mapping["band_id"]].get("region_kind", "unknown"),
                    "image_label": child_mapping["image_label"],
                }
                for child_mapping in child_image_mapping_by_parent.get(band["id"], [])
            ]
            context_note = ""
            if context_ids:
                context_note = (
                    " This enclosing region contains smaller component bands "
                    f"{', '.join(context_ids)}; their contents are context for this "
                    "parent and must not be matched as separate regions. "
                )
            if only_unmatched and contained_ids:
                context_note += (
                    " This is an unmatched-only pass; these listed child IDs are the "
                    "only contained regions to annotate. Do not return other child IDs."
                )
            if band["id"] in pinned_block_by_band:
                context_note += (
                    " This parent already has an established TeX association; "
                    f"use {pinned_block_by_band[band['id']]} as its source block."
                )
            candidate_descriptions = []
            for block in band_candidates:
                block_text = block["text"][:(
                    2000 if context_ids and block["kind"] == "tikz" else 1200
                )]
                candidate_description = (
                    f"- {block['id']} ({block['kind']}): {block_text}"
                )
                if block["kind"] == "tikz":
                    node_text_map = [
                        {
                            "node_name": node_name or "root (unnamed)",
                            "literal_text": node_text,
                        }
                        for node_name, node_text in _tikz_node_entries(block["text"])
                    ]
                    candidate_description += (
                        "\n  Source node-name -> text map: "
                        + json.dumps(node_text_map, ensure_ascii=False)
                    )
                candidate_descriptions.append(candidate_description)
            descriptions.append(
                f"Band {band['id']} (region kind: {band.get('region_kind', 'unknown')})"
                f"{context_note}\nContained children (JSON): "
                f"{json.dumps(children_for_prompt, ensure_ascii=False)}\n"
                f"can match only these TeX blocks:\n"
                + "\n".join(candidate_descriptions)
            )
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{make_crop(band)}"},
            })

        prompt = f"""
Each attached image is a padded local crop for one handwritten region. Its red border label is the exact band ID.
Green numbered boxes map to the "image_label" values in each band's contained-children JSON list.
Use the visual content inside the green box identified by that child's image_label; do not map children by
JSON order or by the order of nodes in the source. The supplied source node-name -> text map identifies
which source node owns each literal string. Map a child only to the node whose text matches that child's
visual content.
Match a band only to one of the TeX block IDs explicitly listed for that band below.
Use the local visual evidence and the supplied TeX source reference. Treat an enclosing region and all
of its enclosed text, arrows, and other components as one matching region; do not match contained bands separately.
Do not reuse a block for substantially overlapping matchable regions, and omit uncertain matches.
Return a JSON object with a "links" array and a "decompositions" array. Each link must contain exact
"band_id", exact "tex_block_id", and a brief "reasoning" sentence.

For a TikZ parent with contained children, return one decomposition with "parent_band_id",
"tex_block_id", "parent_target", "children", and "unmapped". Return a child entry for every
contained-children JSON item; there is no child-count cap. Each child entry must contain its exact
"band_id", exact "image_label", and "visual_text" transcribed from that numbered crop box. Do not
generate node snippets or assign source nodes; the labeler maps transcriptions to exact source node
commands deterministically. Transcribe the full visible contents even when a band contains multiple
nodes; the labeler will flag multi-node bands for review. The source text shown for each candidate
is a reference truncated to at most about 2000 characters; do not invent code unsupported by it.

Produce parent_target = the same TikZ structure with every node's text content emptied (e.g.
"\\node (mel) {{}};"), preserving node names (mel, pas, mod2, official, exam), tree children, and all
"\\draw[arr]" arrows. For each contained child, always return a transcription entry, even if its text is hard to read.
When unreadable, use an empty "visual_text" and also list its exact band ID in "unmapped".
Image box number -> band_id is explicit in the contained-children JSON list. Copy that exact image_label
into the child entry and transcribe that numbered box, not by JSON order or box order. Do not omit
children because there are many.
Only return child IDs that appear in that parent's contained-children JSON list.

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
            max_tokens=9000,
            temperature=0.0,
        )
        response_content = response.choices[0].message.content
        if not isinstance(response_content, str):
            return jsonify({"error": "GPT returned an empty response."}), 502
        raw_responses.append({
            "batch_index": batch_start // 4,
            "band_ids": [band["id"] for band in batch],
            "response_json": response_content,
        })
        raw_response_path.write_text(
            json.dumps(raw_responses, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        try:
            result = json.loads(response_content)
        except json.JSONDecodeError as error:
            return jsonify({"error": f"GPT returned invalid JSON: {error}"}), 502
        if not isinstance(result, dict):
            return jsonify({"error": "GPT response must be a JSON object."}), 502
        returned_links = result.get("links", [])
        if not isinstance(returned_links, list):
            return jsonify({"error": "GPT response must contain a links array."}), 502
        batch_band_ids = {band["id"] for band in batch}
        linked_pairs = {
            (band_id, tex_block_id)
            for band_id, tex_block_id in existing_link_pairs
            if band_id in batch_band_ids
            and tex_block_id in candidate_ids_by_band.get(band_id, set())
        }
        for item in returned_links:
            if not isinstance(item, dict):
                continue
            band_id = item.get("band_id")
            tex_block_id = item.get("tex_block_id")
            if (
                not isinstance(band_id, str)
                or not isinstance(tex_block_id, str)
                or band_id not in allowed_band_ids
                or tex_block_id not in candidate_ids_by_band.get(band_id, set())
                or (band_id, tex_block_id) in seen_links
            ):
                continue
            if (band_id, tex_block_id) in existing_link_pairs:
                linked_pairs.add((band_id, tex_block_id))
                continue
            seen_links.add((band_id, tex_block_id))
            linked_pairs.add((band_id, tex_block_id))
            new_links.append({
                "id": f"gpt_{uuid.uuid4().hex}",
                "band_ids": [band_id],
                "tex_block_ids": [tex_block_id],
                "type": "GPT",
                "meta": {"reasoning": str(item.get("reasoning", ""))},
            })

        returned_decompositions = result.get("decompositions", [])
        if not isinstance(returned_decompositions, list):
            return jsonify({"error": "GPT response must contain a decompositions array."}), 502
        processed_parent_ids = set()
        for item in returned_decompositions:
            if not isinstance(item, dict):
                continue
            parent_id = item.get("parent_band_id")
            tex_block_id = item.get("tex_block_id")
            if not isinstance(parent_id, str) or not isinstance(tex_block_id, str):
                continue
            expected_children = contained_band_ids_by_parent.get(parent_id, [])
            if (
                parent_id not in allowed_band_ids
                or not expected_children
                or parent_id in processed_parent_ids
            ):
                continue
            image_mapping = child_image_mapping_by_parent.get(parent_id, [])
            decomposition_diagnostics.append({
                "type": "child_image_label_mapping",
                "parent_band_id": parent_id,
                "image_label_to_band_id": {
                    child["image_label"]: child["band_id"]
                    for child in image_mapping
                },
            })
            if tex_block_id not in candidate_ids_by_band.get(parent_id, set()):
                decomposition_warnings.append(
                    f"{parent_id}: rejected decomposition for non-candidate TeX block {tex_block_id}."
                )
                continue
            if tex_blocks_by_id.get(tex_block_id, {}).get("kind") != "tikz":
                decomposition_warnings.append(
                    f"{parent_id}: rejected decomposition because {tex_block_id} is not a TikZ block."
                )
                continue
            processed_parent_ids.add(parent_id)

            source_block = tex_blocks_by_id.get(tex_block_id)
            source_tex = (
                source_block.get("text")
                if isinstance(source_block, dict)
                and isinstance(source_block.get("text"), str)
                else None
            )
            parent_target = (
                _empty_tikz_node_text(source_tex)
                if source_tex is not None
                else None
            )
            parent_is_valid = _valid_tikz_fragment(
                parent_target,
                require_picture=True,
            )
            source_options = (
                _tikzpicture_option_list(source_tex)
                if source_tex is not None
                else None
            )
            parent_options = (
                _tikzpicture_option_list(parent_target)
                if isinstance(parent_target, str)
                else None
            )
            options_preserved = source_options == parent_options
            parent_has_ocr = isinstance(parent_target, str) and "_OCR_" in parent_target
            if source_tex is None:
                decomposition_warnings.append(
                    f"{parent_id}: source TeX block {tex_block_id} is unavailable; "
                    "GPT parent target remains only in the raw response log."
                )
            if not parent_is_valid:
                if source_tex is not None:
                    decomposition_warnings.append(
                        f"{parent_id}: source-derived target is not valid structural TikZ."
                    )
            elif parent_has_ocr:
                decomposition_warnings.append(
                    f"{parent_id}: parent target contains a forbidden _OCR_ placeholder and was not saved."
                )
            if source_options and not parent_options:
                decomposition_warnings.append(
                    f"{parent_id}: source-derived target lost the non-empty tikzpicture option list."
                )
            elif not options_preserved:
                decomposition_warnings.append(
                    f"{parent_id}: source-derived target did not preserve the tikzpicture option list."
                )

            parent_target_accepted = (
                source_tex is not None
                and parent_is_valid
                and options_preserved
                and not parent_has_ocr
            )
            if (
                parent_target_accepted
                and (parent_id, tex_block_id) not in linked_pairs
                and (parent_id, tex_block_id) not in existing_link_pairs
            ):
                linked_pairs.add((parent_id, tex_block_id))
                seen_links.add((parent_id, tex_block_id))
                new_links.append({
                    "id": f"gpt_{uuid.uuid4().hex}",
                    "band_ids": [parent_id],
                    "tex_block_ids": [tex_block_id],
                    "type": "GPT",
                    "meta": {
                        "reasoning": "GPT returned a valid TikZ decomposition for this parent."
                    },
                })

            child_items = item.get("children", [])
            if not isinstance(child_items, list):
                decomposition_warnings.append(
                    f"{parent_id}: GPT response children field was not a list."
                )
                child_items = []

            unmapped_value = item.get("unmapped", [])
            if not isinstance(unmapped_value, list):
                decomposition_warnings.append(
                    f"{parent_id}: GPT response unmapped field was not a list."
                )
                unmapped_value = []
            unmapped_ids = {
                child_id for child_id in unmapped_value
                if isinstance(child_id, str)
            }
            expected_child_set = set(expected_children)
            child_entries_by_id = {}
            child_return_order = []
            returned_image_labels = {}
            returned_visual_texts = {}
            unknown_child_ids = []
            malformed_child_entries = []
            for child_item in child_items:
                if not isinstance(child_item, dict) or not isinstance(child_item.get("band_id"), str):
                    malformed_child_entries.append(child_item)
                    continue
                child_id = child_item["band_id"]
                if child_id not in expected_child_set:
                    unknown_child_ids.append(child_item)
                    continue
                child_entries_by_id.setdefault(child_id, []).append(child_item)
                returned_image_labels.setdefault(child_id, []).append(
                    child_item.get("image_label")
                )
                returned_visual_texts.setdefault(child_id, []).append(
                    child_item.get("visual_text")
                )
                if child_id not in child_return_order:
                    child_return_order.append(child_id)

            child_image_labels = {
                child["band_id"]: child["image_label"]
                for child in image_mapping
            }
            child_centers = _child_centers(
                position_band_ids_by_parent.get(parent_id, expected_children),
                bands_by_id,
            )
            child_processing_order = child_return_order + [
                child_id for child_id in expected_children
                if child_id not in child_return_order
            ]
            source_tex = source_tex or ""
            source_node_commands = _tikz_node_commands(source_tex)
            child_matches = {}
            child_text_by_id = {}
            child_text_source_by_id = {}
            for child_id in child_processing_order:
                band = bands_by_id.get(child_id, {})
                visual_text = returned_visual_texts.get(child_id, [None])[0]
                band_text = band.get("text")
                if (
                    isinstance(band_text, str)
                    and _normalize_tikz_literal(band_text)
                    and _normalize_tikz_literal(band_text) != "pending"
                ):
                    child_text_by_id[child_id] = band_text
                    child_text_source_by_id[child_id] = "band.text"
                else:
                    child_text_by_id[child_id] = visual_text
                    child_text_source_by_id[child_id] = (
                        "GPT visual_text"
                        if isinstance(visual_text, str)
                        and _normalize_tikz_literal(visual_text)
                        else None
                    )
                child_matches[child_id] = _match_tikz_child_text(
                    child_text_by_id[child_id],
                    source_node_commands,
                )

            prior_source_assignments = {}
            if only_unmatched:
                for sibling_id in position_band_ids_by_parent.get(parent_id, []):
                    if sibling_id in expected_child_set:
                        continue
                    sibling = bands_by_id.get(sibling_id, {})
                    if (
                        sibling.get("target_tex_block_id") != tex_block_id
                        or sibling.get("target_latex") in (None, "", "PENDING")
                    ):
                        continue
                    prior_commands = _tikz_node_commands(sibling["target_latex"])
                    for prior_command in prior_commands:
                        prior_match = _match_tikz_child_text(
                            prior_command["literal_text"],
                            source_node_commands,
                        )
                        if prior_match.get("status") == "matched":
                            prior_source_assignments.setdefault(
                                prior_match["node_index"],
                                [],
                            ).append(sibling_id)

            _resolve_child_node_assignments(
                child_matches,
                child_centers,
                source_node_commands,
                prior_source_assignments,
            )

            valid_child_snippets = {}
            for child_id in child_processing_order:
                match = child_matches[child_id]
                matched_node = (
                    source_node_commands[match["node_index"]]
                    if match.get("status") == "matched"
                    else None
                )
                candidate_nodes = [
                    source_node_commands[index]
                    for index in match.get("candidate_indices", [])
                ]
                snippet = match.get("command") if matched_node else None
                snippet_valid = _valid_tikz_fragment(
                    snippet,
                    require_node=True,
                )
                entries = child_entries_by_id.get(child_id, [])
                returned_image_label = (
                    returned_image_labels.get(child_id, [None])[0]
                )
                child_text_source = child_text_source_by_id[child_id]
                image_label_matches = (
                    str(returned_image_label) == child_image_labels.get(child_id)
                    if child_text_source == "GPT visual_text"
                    and returned_image_label is not None
                    else None
                )
                rejection_reasons = []
                if match.get("status") != "matched":
                    rejection_reasons.append(
                        match.get("reason") or "No deterministic source-node match was found."
                    )
                if len(entries) > 1:
                    rejection_reasons.append(
                        "GPT returned duplicate entries for this child band ID."
                    )
                if (
                    child_text_source == "GPT visual_text"
                    and not image_label_matches
                ):
                    rejection_reasons.append(
                        f"child {child_id} image_label does not match its numbered crop box"
                    )
                if match.get("status") == "matched" and not snippet_valid:
                    rejection_reasons.append(
                        "Source node command failed _valid_tikz_fragment(require_node=True)."
                    )
                if not parent_target_accepted:
                    rejection_reasons.append(
                        "Parent target is invalid or contains a forbidden _OCR_ placeholder."
                    )
                accepted = not rejection_reasons
                rejection_reason = "; ".join(rejection_reasons) or None
                if accepted:
                    valid_child_snippets[child_id] = snippet.strip()
                else:
                    for reason in rejection_reasons:
                        decomposition_warnings.append(
                            f"{parent_id}: child {child_id} rejected: {reason}"
                        )

                previous_band = bands_by_id.get(child_id, {})
                cleared_previous_target = (
                    parent_target_accepted
                    and match.get("status") in {"multi_node", "conflict"}
                    and previous_band.get("target_latex") not in (None, "", "PENDING")
                )
                if (
                    parent_target_accepted
                    and match.get("status") in {"multi_node", "conflict"}
                ):
                    target_latex, target_tex_block_id = "PENDING", None
                    kept_previous_target = False
                else:
                    (
                        target_latex,
                        target_tex_block_id,
                        kept_previous_target,
                    ) = _child_target_result(
                        previous_band,
                        accepted=accepted,
                        snippet=snippet,
                        tex_block_id=tex_block_id,
                    )
                child_diagnostics = {
                    "parent_band_id": parent_id,
                    "band_id": child_id,
                    "image_label": child_image_labels.get(child_id),
                    "returned_image_label": returned_image_label,
                    "image_label_matches": image_label_matches,
                    "visual_text_matches_snippet": None,
                    "visual_text_matches_source": match.get("status") in {
                        "matched",
                        "multi_node",
                    },
                    "visual_text_similarity": match.get("score"),
                    "visual_text_check_skipped": not bool(child_text_by_id.get(child_id)),
                    "position_matches_expected": None,
                    "bbox": bands_by_id.get(child_id, {}).get("bbox"),
                    "returned": bool(entries),
                    "valid_tikz": snippet_valid,
                    "literal_text_found_in_source": match.get("status") in {"matched", "multi_node"},
                    "node_name_matches": match.get("status") == "matched",
                    "snippet_returned": False,
                    "snippet_count": 0,
                    "passed_tikz_fragment_validation": snippet_valid,
                    "snippet_validations": [],
                    "child_text": child_text_by_id.get(child_id),
                    "child_text_source": child_text_source,
                    "mapping_method": match.get("method"),
                    "mapping_status": match.get("status"),
                    "matched_source_node_index": match.get("node_index"),
                    "matched_source_node_name": matched_node.get("node_name") if matched_node else None,
                    "matched_source_node_text": matched_node.get("literal_text") if matched_node else None,
                    "matched_source_node_command": snippet,
                    "candidate_source_node_indices": match.get("candidate_indices", []),
                    "candidate_source_nodes": [
                        {
                            "index": node["index"],
                            "node_name": node["node_name"],
                            "literal_text": node["literal_text"],
                        }
                        for node in candidate_nodes
                    ],
                    "gpt_marked_unmapped": child_id in unmapped_ids,
                    "accepted": accepted,
                    "rejection_reason": rejection_reason,
                    "kept_previous_target": kept_previous_target,
                    "cleared_previous_target": cleared_previous_target,
                }
                if child_id in unmapped_ids and accepted:
                    decomposition_warnings.append(
                        f"{parent_id}: child {child_id} was marked unmapped by GPT "
                        "but received a deterministic source-node match."
                    )
                decomposition_diagnostics.append(child_diagnostics)

                targets.append({
                    "band_id": child_id,
                    "tex_block_id": target_tex_block_id,
                    "target_latex": target_latex,
                })

            for child_item in unknown_child_ids:
                child_id = child_item["band_id"]
                unknown_visual_text = child_item.get("visual_text")
                unknown_previous_target = bands_by_id.get(
                    child_id,
                    {},
                ).get("target_latex")
                decomposition_diagnostics.append({
                    "parent_band_id": parent_id,
                    "band_id": child_id,
                    "image_label": None,
                    "returned_image_label": child_item.get("image_label"),
                    "image_label_matches": False,
                    "visual_text_matches_snippet": None,
                    "visual_text_similarity": None,
                    "visual_text_check_skipped": not bool(unknown_visual_text),
                    "position_matches_expected": None,
                    "bbox": bands_by_id.get(child_id, {}).get("bbox"),
                    "returned": True,
                    "valid_tikz": False,
                    "literal_text_found_in_source": False,
                    "node_name_matches": False,
                    "snippet_returned": False,
                    "snippet_count": 0,
                    "passed_tikz_fragment_validation": False,
                    "snippet_validations": [],
                    "visual_text": unknown_visual_text,
                    "mapping_status": "rejected_child_id",
                    "accepted": False,
                    "rejection_reason": "Child band ID is not in this parent's contained_band_ids.",
                    "kept_previous_target": (
                        unknown_previous_target not in (None, "", "PENDING")
                    ),
                })
                decomposition_warnings.append(
                    f"{parent_id}: child {child_id} rejected: band ID is not in contained_band_ids."
                )
            if unknown_child_ids:
                decomposition_warnings.append(
                    f"{parent_id}: rejected child IDs not in contained_band_ids: "
                    f"{', '.join(item['band_id'] for item in unknown_child_ids)}."
                )
            for child_item in malformed_child_entries:
                malformed_visual_text = (
                    child_item.get("visual_text")
                    if isinstance(child_item, dict)
                    else None
                )
                decomposition_diagnostics.append({
                    "parent_band_id": parent_id,
                    "band_id": child_item.get("band_id") if isinstance(child_item, dict) else None,
                    "image_label": None,
                    "returned_image_label": None,
                    "image_label_matches": False,
                    "visual_text_matches_snippet": None,
                    "visual_text_check_skipped": not bool(malformed_visual_text),
                    "position_matches_expected": None,
                    "bbox": None,
                    "returned": isinstance(child_item, dict),
                    "valid_tikz": False,
                    "literal_text_found_in_source": False,
                    "node_name_matches": False,
                    "snippet_returned": False,
                    "snippet_count": 0,
                    "passed_tikz_fragment_validation": False,
                    "snippet_validations": [],
                    "visual_text": malformed_visual_text,
                    "mapping_status": "malformed_child_entry",
                    "accepted": False,
                    "rejection_reason": "Child entry must be an object with a string band_id.",
                    "visual_text_similarity": None,
                    "kept_previous_target": False,
                })
                malformed_id = (
                    child_item.get("band_id")
                    if isinstance(child_item, dict)
                    else "(missing ID)"
                )
                decomposition_warnings.append(
                    f"{parent_id}: child {malformed_id} rejected: "
                    "entry must be an object with a string band_id."
                )
            if malformed_child_entries:
                decomposition_warnings.append(
                    f"{parent_id}: rejected {len(malformed_child_entries)} malformed child entries."
                )

            unexpected_unmapped_ids = unmapped_ids - expected_child_set
            if unexpected_unmapped_ids:
                decomposition_warnings.append(
                    f"{parent_id}: rejected unmapped IDs not in contained_band_ids: "
                    f"{', '.join(sorted(unexpected_unmapped_ids))}."
                )

            if parent_target_accepted:
                child_literals = _child_literal_texts(
                    {
                        child_id: valid_child_snippets.get(child_id)
                        for child_id in expected_children
                    },
                    bands_by_id,
                    source_tex,
                )
                parent_normalized = re.sub(r"\s+", " ", parent_target).casefold()
                literal_matches = [
                    literal for literal in child_literals
                    if literal in parent_normalized
                ]
                if literal_matches:
                    decomposition_warnings.append(
                        f"{parent_id}: parent target contains literal child text: "
                        f"{', '.join(literal_matches)}."
                    )
                targets.append({
                    "band_id": parent_id,
                    "tex_block_id": tex_block_id,
                    "target_latex": parent_target.strip(),
                })

                missing_node_names = []
                for child_id, snippet in valid_child_snippets.items():
                    node_name, _ = _tikz_node_parts(snippet)
                    if not node_name:
                        continue
                    parent_node_pattern = (
                        rf"(?:\\)?node\b(?:\s*\[[^\]]*\])?"
                        rf"\s*\(\s*{re.escape(node_name)}\s*\)"
                    )
                    if (
                        not re.search(parent_node_pattern, parent_target)
                        or not re.search(rf"\b{re.escape(node_name)}\b", parent_target)
                    ):
                        missing_node_names.append(f"{node_name} ({child_id})")
                if missing_node_names:
                    decomposition_warnings.append(
                        f"{parent_id}: parent target is missing node names from child snippets: "
                        f"{', '.join(missing_node_names)}."
                    )
            else:
                targets.append({
                    "band_id": parent_id,
                    "tex_block_id": None,
                    "target_latex": "PENDING",
                })
        for band_id, tex_block_id in linked_pairs:
            if (
                context_band_ids.get(band_id)
                and tex_blocks_by_id.get(tex_block_id, {}).get("kind") == "tikz"
                and band_id not in processed_parent_ids
            ):
                image_mapping = child_image_mapping_by_parent.get(band_id, [])
                decomposition_diagnostics.append({
                    "type": "child_image_label_mapping",
                    "parent_band_id": band_id,
                    "image_label_to_band_id": {
                        child["image_label"]: child["band_id"]
                        for child in image_mapping
                    },
                })
                decomposition_warnings.append(
                    f"{band_id}: no TikZ decomposition was returned; deriving the "
                    "parent and any unambiguous child targets from saved source text."
                )
                source_block = tex_blocks_by_id.get(tex_block_id)
                source_tex = (
                    source_block.get("text")
                    if isinstance(source_block, dict)
                    and isinstance(source_block.get("text"), str)
                    else None
                )
                parent_target = (
                    _empty_tikz_node_text(source_tex)
                    if source_tex is not None
                    else None
                )
                source_options = (
                    _tikzpicture_option_list(source_tex)
                    if source_tex is not None
                    else None
                )
                parent_options = (
                    _tikzpicture_option_list(parent_target)
                    if isinstance(parent_target, str)
                    else None
                )
                parent_target_accepted = (
                    source_tex is not None
                    and _valid_tikz_fragment(parent_target, require_picture=True)
                    and source_options == parent_options
                    and "_OCR_" not in parent_target
                )
                if not parent_target_accepted:
                    decomposition_warnings.append(
                        f"{band_id}: source-derived parent target is unavailable or invalid."
                    )
                targets.append({
                    "band_id": band_id,
                    "tex_block_id": tex_block_id if parent_target_accepted else None,
                    "target_latex": (
                        parent_target.strip()
                        if parent_target_accepted
                        else "PENDING"
                    ),
                })
                decomposition_diagnostics.append({
                    "type": "source_derived_parent_target",
                    "parent_band_id": band_id,
                    "tex_block_id": tex_block_id,
                    "accepted": parent_target_accepted,
                    "reason": None if parent_target_accepted else "Source block or structure invalid.",
                })
                fallback_child_ids = [
                    child["band_id"] for child in image_mapping
                ]
                fallback_child_centers = _child_centers(
                    position_band_ids_by_parent.get(band_id, fallback_child_ids),
                    bands_by_id,
                )
                fallback_node_commands = _tikz_node_commands(source_tex or "")
                fallback_matches = {}
                for child_id in fallback_child_ids:
                    child_text = bands_by_id.get(child_id, {}).get("text")
                    if (
                        isinstance(child_text, str)
                        and _normalize_tikz_literal(child_text) == "pending"
                    ):
                        child_text = None
                    fallback_matches[child_id] = _match_tikz_child_text(
                        child_text,
                        fallback_node_commands,
                    )

                fallback_prior_assignments = {}
                if only_unmatched:
                    for sibling_id in position_band_ids_by_parent.get(
                        band_id,
                        [],
                    ):
                        if sibling_id in fallback_child_ids:
                            continue
                        sibling = bands_by_id.get(sibling_id, {})
                        if (
                            sibling.get("target_tex_block_id") != tex_block_id
                            or sibling.get("target_latex") in (None, "", "PENDING")
                        ):
                            continue
                        for prior_command in _tikz_node_commands(
                            sibling["target_latex"]
                        ):
                            prior_match = _match_tikz_child_text(
                                prior_command["literal_text"],
                                fallback_node_commands,
                            )
                            if prior_match.get("status") == "matched":
                                fallback_prior_assignments.setdefault(
                                    prior_match["node_index"],
                                    [],
                                ).append(sibling_id)
                _resolve_child_node_assignments(
                    fallback_matches,
                    fallback_child_centers,
                    fallback_node_commands,
                    fallback_prior_assignments,
                )

                for child in image_mapping:
                    child_id = child["band_id"]
                    match = fallback_matches[child_id]
                    matched_node = (
                        fallback_node_commands[match["node_index"]]
                        if match.get("status") == "matched"
                        else None
                    )
                    snippet = match.get("command") if matched_node else None
                    snippet_valid = _valid_tikz_fragment(
                        snippet,
                        require_node=True,
                    )
                    accepted = (
                        parent_target_accepted
                        and match.get("status") == "matched"
                        and snippet_valid
                    )
                    previous_band = bands_by_id.get(child_id, {})
                    cleared_previous_target = (
                        parent_target_accepted
                        and match.get("status") in {"multi_node", "conflict"}
                        and previous_band.get("target_latex") not in (None, "", "PENDING")
                    )
                    if (
                        parent_target_accepted
                        and match.get("status") in {"multi_node", "conflict"}
                    ):
                        target_latex, target_tex_block_id = "PENDING", None
                        kept_previous_target = False
                    else:
                        (
                            target_latex,
                            target_tex_block_id,
                            kept_previous_target,
                        ) = _child_target_result(
                            previous_band,
                            accepted=accepted,
                            snippet=snippet,
                            tex_block_id=tex_block_id,
                        )
                    rejection_reason = None
                    if match.get("status") != "matched":
                        rejection_reason = (
                            match.get("reason")
                            or "No deterministic source-node match was found in band.text."
                        )
                    elif not snippet_valid:
                        rejection_reason = (
                            "Source node command failed "
                            "_valid_tikz_fragment(require_node=True)."
                        )
                    elif not parent_target_accepted:
                        rejection_reason = "Parent target is invalid."
                    decomposition_diagnostics.append({
                        "parent_band_id": band_id,
                        "band_id": child_id,
                        "image_label": child["image_label"],
                        "returned_image_label": None,
                        "image_label_matches": None,
                        "visual_text_matches_snippet": None,
                        "visual_text_matches_source": match.get("status") in {
                            "matched",
                            "multi_node",
                        },
                        "visual_text_similarity": match.get("score"),
                        "visual_text_check_skipped": not bool(
                            bands_by_id.get(child_id, {}).get("text")
                        ),
                        "position_matches_expected": None,
                        "bbox": bands_by_id.get(child_id, {}).get("bbox"),
                        "returned": False,
                        "valid_tikz": snippet_valid,
                        "literal_text_found_in_source": match.get("status") in {
                            "matched",
                            "multi_node",
                        },
                        "node_name_matches": match.get("status") == "matched",
                        "snippet_returned": False,
                        "snippet_count": 0,
                        "passed_tikz_fragment_validation": snippet_valid,
                        "child_text": bands_by_id.get(child_id, {}).get("text"),
                        "child_text_source": "band.text",
                        "mapping_method": match.get("method"),
                        "mapping_status": match.get("status"),
                        "matched_source_node_index": match.get("node_index"),
                        "matched_source_node_name": (
                            matched_node.get("node_name") if matched_node else None
                        ),
                        "matched_source_node_text": (
                            matched_node.get("literal_text") if matched_node else None
                        ),
                        "matched_source_node_command": snippet,
                        "candidate_source_node_indices": match.get(
                            "candidate_indices",
                            [],
                        ),
                        "accepted": accepted,
                        "rejection_reason": rejection_reason,
                        "kept_previous_target": kept_previous_target,
                        "cleared_previous_target": cleared_previous_target,
                    })
                    if rejection_reason:
                        decomposition_warnings.append(
                            f"{band_id}: child {child_id} unresolved: "
                            f"{rejection_reason}"
                        )
                    targets.append({
                        "band_id": child_id,
                        "tex_block_id": target_tex_block_id,
                        "target_latex": target_latex,
                    })
        if only_unmatched:
            for band in batch:
                if (
                    contained_band_ids_by_parent.get(band["id"])
                    and band["id"] not in processed_parent_ids
                    and not any(pair[0] == band["id"] for pair in linked_pairs)
                ):
                    decomposition_warnings.append(
                        f"{band['id']}: no TikZ decomposition was returned for its "
                        "remaining contained bands."
                    )

    return jsonify({
        "links": new_links,
        "targets": targets,
        "decomposition_warnings": list(dict.fromkeys(decomposition_warnings)),
        "decomposition_diagnostics": decomposition_diagnostics,
    })

@app.route("/api/courses/<path:key>/labels", methods=["GET", "POST"])
def api_labels(key):
    p = LABELS_DIR / _label_filename(key)
    if request.method == "POST":
        label_data = request.get_json(silent=True)
        if not isinstance(label_data, dict):
            return jsonify({"error": "Labels must be a JSON object."}), 400
        bands = label_data.get("bands")
        if (
            not isinstance(bands, list)
            or any(not isinstance(band, dict) or "id" not in band for band in bands)
        ):
            return jsonify({"error": "Labels must contain a bands list with band IDs."}), 400
        band_ids = [band["id"] for band in bands]
        if any(not isinstance(band_id, str) or not band_id for band_id in band_ids):
            return jsonify({"error": "Every band must have a non-empty string ID."}), 400
        if len(set(band_ids)) != len(band_ids):
            return jsonify({"error": "Band IDs must be unique."}), 400

        _annotate_band_containment(bands)
        p.write_text(json.dumps(label_data, indent=2), encoding="utf-8")
        summary_path, _ = _write_band_summary(p, bands)
        return jsonify({
            "ok": True,
            "path": str(p),
            "summary_path": str(summary_path),
        })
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