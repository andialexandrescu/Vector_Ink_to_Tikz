import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
import re
from pathlib import Path

from PIL import Image

import app


HERE = Path(__file__).resolve().parent
ROOT = app.ROOT
LABELS_DIR = HERE / "labels"
TRAINING_PAIRS_DIR = ROOT / "data" / "training_pairs"
NORMALIZATION_WIDTH = 20.0
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
AT_COORDINATE = re.compile(
    rf"\bat\s*\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)"
)
NODE_TOKEN = re.compile(
    r"(?<![A-Za-z])(?:\\)?node(?=\s*(?:\[|\(|\{|at\b))"
)
RELATIVE_POSITION = re.compile(
    r"(?P<directions>above|below|left|right)"
    r"(?:\s+(?P<second>left|right))?\s*="
    r"[^,\]]*?\bof\s+(?P<reference>[A-Za-z0-9_:.-]+)"
)
SYMBOL_ONLY = {
    "+", "-", "−", "=", "×", "·", "÷", "⊕", "→", "←", "↔",
    r"\rightarrow", r"\to", r"\oplus", r"\cdot", r"\times", r"\sum",
    r"\neq", "<", ">", "≤", "≥",
}


def _course_label_path(course_key):
    requested = course_key.strip().lower()
    if requested.endswith(".json"):
        requested = requested[:-5]
    paths = [
        path for path in sorted(LABELS_DIR.glob("*.json"))
        if not path.stem.endswith(("_summary", "_gpt_decomp_raw", "_match_diagnostics"))
    ]
    exact = []
    for path in paths:
        labels = json.loads(path.read_text(encoding="utf-8"))
        saved_key = str(labels.get("course_key", "")).strip().lower()
        aliases = {
            path.stem.lower(),
            saved_key,
            re.sub(r"\s+", "_", saved_key),
        }
        if requested in aliases:
            exact.append(path)
    if not exact:
        suffix = [
            path for path in paths
            if path.stem.lower().endswith("_" + requested)
        ]
        if len(suffix) == 1:
            return suffix[0]
        if len(suffix) > 1:
            raise ValueError(f"Ambiguous course key {course_key!r}")
        raise FileNotFoundError(f"No label JSON found for course key {course_key!r}")
    if len(exact) != 1:
        raise ValueError(f"Ambiguous course key {course_key!r}")
    return exact[0]


def _load_course(label_path):
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    raw_path = label_path.with_name(
        f"{label_path.stem}_match_diagnostics.json"
    )
    diagnostics = (
        json.loads(raw_path.read_text(encoding="utf-8"))
        if raw_path.is_file()
        else {"parents": [], "diagnostics_missing": True}
    )
    course_key = labels.get("course_key")
    if not isinstance(course_key, str):
        raise ValueError(f"{label_path}: missing course_key")
    course = app._get_course(course_key)
    return labels, diagnostics, course


def _inkml_to_pdf_rect(band, ink_bbox, pdf_ink_bbox, page_rect):
    crop_bbox = band.get("gpt_crop_bbox") or band.get("bbox")
    if not isinstance(crop_bbox, list) or len(crop_bbox) != 4:
        raise ValueError(f"Band {band.get('id')} has no valid crop bbox")
    bx0, by0, bx1, by1 = map(float, crop_bbox)
    include_polygons = band.get("gpt_include_polygons") or []
    included_points = [
        point
        for polygon in include_polygons
        if isinstance(polygon, list)
        for point in polygon
        if isinstance(point, (list, tuple)) and len(point) == 2
    ]
    if included_points and not band.get("gpt_crop_bbox"):
        bx0 = min(bx0, *(point[0] for point in included_points))
        by0 = min(by0, *(point[1] for point in included_points))
        bx1 = max(bx1, *(point[0] for point in included_points))
        by1 = max(by1, *(point[1] for point in included_points))

    ix0, iy0, ix1, iy1 = ink_bbox
    px0, py0, px1, py1 = pdf_ink_bbox
    sx = (px1 - px0) / max(ix1 - ix0, 1e-6)
    sy = (py1 - py0) / max(iy1 - iy0, 1e-6)
    pdf_x0, pdf_y0 = (bx0 - ix0) * sx + px0, (by0 - iy0) * sy + py0
    pdf_x1, pdf_y1 = (bx1 - ix0) * sx + px0, (by1 - iy0) * sy + py0
    padding = max(18.0, (pdf_x1 - pdf_x0) * 0.2, (pdf_y1 - pdf_y0) * 0.2)
    rect = app.pymupdf.Rect(
        max(page_rect.x0, pdf_x0 - padding),
        max(page_rect.y0, pdf_y0 - padding),
        min(page_rect.x1, pdf_x1 + padding),
        min(page_rect.y1, pdf_y1 + padding),
    )
    if rect.is_empty or rect.is_infinite:
        raise ValueError(f"Band {band.get('id')} has an invalid padded crop")
    return rect


def _render_band_crop(band, labels, page, pdf_ink_bbox):
    ink_bbox = labels.get("ink_bbox")
    if not isinstance(ink_bbox, list) or len(ink_bbox) != 4:
        raise ValueError("Label JSON has no valid ink_bbox")
    rect = _inkml_to_pdf_rect(
        band,
        ink_bbox,
        pdf_ink_bbox,
        page.rect,
    )
    pixmap = page.get_pixmap(dpi=200, clip=rect)
    with Image.open(io.BytesIO(pixmap.tobytes("png"))) as opened_image:
        image = opened_image.convert("RGB")
    return app._apply_gpt_crop_mask(
        image,
        band,
        ink_bbox,
        pdf_ink_bbox,
        pixmap,
    )


def _node_header_and_name(command):
    match = NODE_TOKEN.search(command)
    if match is None:
        return None, None
    node_name, body_span = app._tikz_node_body_span(command, match.end())
    if body_span is None:
        return node_name, None
    return node_name, command[:body_span[0]]


def _node_coordinate(command):
    _, header = _node_header_and_name(command)
    if header is None:
        return None
    match = AT_COORDINATE.search(header)
    if match is None:
        return None
    return tuple(map(float, match.groups()))


def _coordinate_positions(source_nodes, source_tex):
    node_names = {}
    positions = {}
    relative = {}
    for node in source_nodes:
        name, header = _node_header_and_name(node["command"])
        if name:
            node_names[name] = node["index"]
        position = _node_coordinate(node["command"])
        if position is not None:
            positions[node["index"]] = position
        elif header is not None:
            for option in re.findall(r"\[([^\[\]]*)\]", header):
                relation = RELATIVE_POSITION.search(option)
                if relation:
                    relative[node["index"]] = (
                        relation.group("directions"),
                        relation.group("second"),
                        relation.group("reference"),
                    )
                    break

    named_positions = {}
    coordinate_pattern = re.compile(
        rf"\\coordinate\s*\(\s*([A-Za-z0-9_:.-]+)\s*\)\s*"
        rf"at\s*\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)"
    )
    for match in coordinate_pattern.finditer(source_tex):
        named_positions[match.group(1)] = (
            float(match.group(2)),
            float(match.group(3)),
        )

    unresolved = dict(relative)
    for _ in range(len(source_nodes)):
        progress = False
        for index, (direction, second, reference) in list(unresolved.items()):
            reference_position = named_positions.get(reference)
            reference_index = node_names.get(reference)
            if reference_position is None and reference_index is not None:
                reference_position = positions.get(reference_index)
            if reference_position is None:
                continue
            x, y = reference_position
            directions = [direction, second] if second else [direction]
            if "right" in directions:
                x += 1.0
            if "left" in directions:
                x -= 1.0
            if "above" in directions:
                y += 1.0
            if "below" in directions:
                y -= 1.0
            positions[index] = (x, y)
            del unresolved[index]
            progress = True
        if not progress:
            break
    return positions


def _ordered_multi_node_commands(child_diagnostic, source_nodes, positions):
    candidates = child_diagnostic.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 2:
        return None, "multi_node_diagnostics_have_no_definitive_candidates"
    nodes_by_index = {node["index"]: node for node in source_nodes}
    ordered = []
    seen_indices = set()
    for candidate in candidates:
        index = candidate.get("index") if isinstance(candidate, dict) else None
        if (
            not isinstance(index, int)
            or index in seen_indices
            or index not in nodes_by_index
            or candidate.get("command") != nodes_by_index[index]["command"]
        ):
            return None, "multi_node_candidates_do_not_match_source_block"
        seen_indices.add(index)
        if index not in positions:
            return None, "multi_node_candidate_missing_spatial_position"
        node = nodes_by_index[index]
        ordered.append((positions[index][1], positions[index][0], index, node["command"]))
    ordered.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [item[3] for item in ordered], None


def _link_block_ids(labels):
    blocks_by_band = {}
    for link in labels.get("links") or []:
        if not isinstance(link, dict):
            continue
        band_ids = link.get("band_ids") or []
        block_ids = link.get("tex_block_ids") or []
        if len(block_ids) == 1:
            for band_id in band_ids:
                if isinstance(band_id, str):
                    blocks_by_band.setdefault(band_id, block_ids[0])
    return blocks_by_band


def _source_blocks(labels):
    return {
        block["id"]: block["text"]
        for block in labels.get("tex_blocks") or []
        if (
            isinstance(block, dict)
            and isinstance(block.get("id"), str)
            and isinstance(block.get("text"), str)
        )
    }


def _slug(label_path):
    return label_path.stem


def _has_non_pending_target(band):
    target = band.get("target_latex")
    return (
        isinstance(target, str)
        and bool(target.strip())
        and target.strip().upper() != "PENDING"
    )


def _safe_band_filename(band_id):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", band_id):
        raise ValueError(f"Unsafe band ID for crop filename: {band_id!r}")
    return f"{band_id}.png"


def _coordinate_range(course_records):
    values = []
    for course in course_records:
        source_tex = course["course"]["tex"].read_text(errors="replace")
        for node in app._tikz_node_commands(source_tex):
            position = _node_coordinate(node["command"])
            if position is not None:
                values.append(position[0])
    if not values:
        raise ValueError("No positioned TikZ nodes found in the selected courses")
    return min(values), max(values), len(values)


def _export_course(label_path):
    labels, diagnostics, course = _load_course(label_path)
    bands = labels.get("bands")
    if not isinstance(bands, list):
        raise ValueError(f"{label_path}: bands must be an array")
    bands_by_id = {
        band["id"]: band
        for band in bands
        if isinstance(band, dict) and isinstance(band.get("id"), str)
    }
    blocks = _source_blocks(labels)
    links_by_band = _link_block_ids(labels)
    diag_parents = {
        (parent.get("parent_id"), parent.get("tex_block_id")): parent
        for parent in diagnostics.get("parents", [])
        if isinstance(parent, dict)
    }
    pdf_ink_bbox = app._pdf_ink_bbox(course["pdf"])
    page_ink_width = pdf_ink_bbox[2] - pdf_ink_bbox[0]
    if page_ink_width <= 0:
        raise ValueError(f"{label_path}: PDF ink bbox has zero width")
    scale_factor = 1.0
    output_dir = TRAINING_PAIRS_DIR / _slug(label_path)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    pairs = []
    skipped = Counter()
    seen_band_ids = set()
    rendered_bands = set()
    doc = app.pymupdf.open(course["pdf"])
    page = doc[0]

    def skip(band_id, reason):
        skipped[reason] += 1

    def emit_pair(band_id, parent_id, kind, target, tex_block_id):
        if band_id in seen_band_ids:
            skip(band_id, "duplicate_band_id")
            return
        band = bands_by_id.get(band_id)
        if band is None:
            skip(band_id, "band_not_found")
            return
        if not isinstance(target, str) or not target.strip():
            skip(band_id, "empty_target")
            return
        if "_OCR_" in target:
            skip(band_id, "ocr_placeholder_in_target")
            return
        crop_name = _safe_band_filename(band_id)
        crop_path = crops_dir / crop_name
        if band_id not in rendered_bands:
            image = _render_band_crop(band, labels, page, pdf_ink_bbox)
            image.save(crop_path, format="PNG")
            rendered_bands.add(band_id)
        pairs.append({
            "band_id": band_id,
            "parent_id": parent_id,
            "kind": kind,
            "image_path": (crop_path.relative_to(ROOT)).as_posix(),
            "target_tikz": target,
            "source_tex_block_id": tex_block_id,
            "split": "undecided",
        })
        seen_band_ids.add(band_id)

    try:
        for band_id, band in bands_by_id.items():
            contained = band.get("contained_band_ids")
            block_id = band.get("target_tex_block_id") or links_by_band.get(band_id)
            if not isinstance(contained, list) or not contained or not block_id:
                continue
            source_block = blocks.get(block_id)
            if source_block is None:
                skip(band_id, "structural_source_block_missing")
                continue
            if not _has_non_pending_target(band):
                skip(band_id, "structural_target_pending")
                continue
            emit_pair(
                band_id,
                None,
                "structural",
                source_block,
                block_id,
            )

        for (parent_id, _block_id), parent_diagnostic in diag_parents.items():
            if not isinstance(parent_id, str):
                continue
            block_id = parent_diagnostic.get("tex_block_id")
            source_block = blocks.get(block_id)
            source_nodes = (
                app._tikz_node_commands(source_block)
                if isinstance(source_block, str)
                else []
            )
            positions = (
                _coordinate_positions(source_nodes, source_block)
                if isinstance(source_block, str)
                else {}
            )
            for child in parent_diagnostic.get("children") or []:
                if not isinstance(child, dict):
                    continue
                band_id = child.get("band_id")
                band = bands_by_id.get(band_id)
                if not isinstance(band_id, str) or band is None:
                    skip(str(band_id), "band_not_found")
                    continue
                status = child.get("status")
                if status == "matched":
                    if not _has_non_pending_target(band):
                        skip(band_id, "matched_child_target_pending")
                        continue
                    candidates = child.get("candidates")
                    if (
                        not isinstance(candidates, list)
                        or len(candidates) != 1
                        or not isinstance(candidates[0], dict)
                    ):
                        skip(band_id, "matched_child_missing_unique_candidate")
                        continue
                    candidate = candidates[0]
                    index = candidate.get("index")
                    source_node = next(
                        (node for node in source_nodes if node["index"] == index),
                        None,
                    )
                    if (
                        source_node is None
                        or candidate.get("command") != source_node["command"]
                    ):
                        skip(band_id, "matched_child_candidate_not_in_source")
                        continue
                    emit_pair(
                        band_id,
                        parent_id,
                        "text",
                        source_node["command"],
                        block_id,
                    )
                elif status == "multi_node":
                    if source_block is None:
                        skip(band_id, "multi_node_source_block_missing")
                        continue
                    commands, reason = _ordered_multi_node_commands(
                        child,
                        source_nodes,
                        positions,
                    )
                    if reason:
                        skip(band_id, reason)
                        continue
                    emit_pair(
                        band_id,
                        parent_id,
                        "text_block",
                        " ".join(commands),
                        block_id,
                    )
                elif status == "ambiguous":
                    skip(band_id, "ambiguous")
                else:
                    skip(band_id, f"pending_{status or 'unknown'}")
        if diagnostics.get("diagnostics_missing"):
            for band in bands:
                if isinstance(band, dict) and band.get("container_band_id"):
                    skip(band.get("id"), "match_diagnostics_missing")
    finally:
        doc.close()

    TRAINING_PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = output_dir / "pairs.json"
    pairs_path.write_text(
        json.dumps(pairs, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    counts = Counter(pair["kind"] for pair in pairs)
    manifest = {
        "course_key": labels["course_key"],
        "structural": counts["structural"],
        "text": counts["text"],
        "text_block": counts["text_block"],
        "skipped": sum(skipped.values()),
        "skipped_by_reason": dict(sorted(skipped.items())),
        "normalization_width": NORMALIZATION_WIDTH,
        "page_ink_width": page_ink_width,
        "scale_factor": scale_factor,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest, pairs_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "course_keys",
        nargs="+",
        help="One or more saved course keys or label filename stems",
    )
    args = parser.parse_args(argv)
    label_paths = [_course_label_path(key) for key in args.course_keys]
    label_paths = list(dict.fromkeys(label_paths))
    course_records = [
        {"label_path": path, "course": _load_course(path)[2]}
        for path in label_paths
    ]
    x_min, x_max, node_count = _coordinate_range(course_records)
    print(
        f"Observed x-range across {node_count} positioned node commands "
        f"= {x_min:g}..{x_max:g}; canonical width W={NORMALIZATION_WIDTH:g}. "
        "Targets retain their source coordinates without scaling."
    )

    exported = []
    for label_path in label_paths:
        manifest, pairs_path = _export_course(
            label_path,
        )
        exported.append((manifest, pairs_path))
        print(f"  pairs: {pairs_path}")
        print(f"  normalization width={manifest['normalization_width']}, "
              f"page_ink_width={manifest['page_ink_width']:.6g}, "
              f"target scale={manifest['scale_factor']:.12g} (verbatim)")
    print("\nExport summary")
    print(f"{'course':34} {'structural':>10} {'text':>7} {'text_block':>11} {'skipped':>8}")
    print("-" * 76)
    for manifest, _ in exported:
        print(
            f"{manifest['course_key']:34} "
            f"{manifest['structural']:10d} {manifest['text']:7d} "
            f"{manifest['text_block']:11d} {manifest['skipped']:8d}"
        )
        if manifest["skipped_by_reason"]:
            print(f"  skipped_by_reason: {manifest['skipped_by_reason']}")


if __name__ == "__main__":
    main()
