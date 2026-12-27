import argparse
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS_DIR = HERE / "labels"


def _course_label_paths():
    return [
        path
        for path in sorted(LABELS_DIR.glob("*.json"))
        if not path.stem.endswith(("_summary", "_gpt_decomp_raw", "_match_diagnostics"))
    ]


def _resolve_course_path(course_key, label_paths):
    requested = course_key.strip().lower()
    if requested.endswith(".json"):
        requested = requested[:-5]

    exact_matches = []
    for path in label_paths:
        stem = path.stem.lower()
        data = json.loads(path.read_text(encoding="utf-8"))
        saved_key = data.get("course_key")
        aliases = {stem}
        if isinstance(saved_key, str):
            aliases.add(saved_key.strip().lower())
            aliases.add(re.sub(r"\s+", "_", saved_key.strip().lower()))
        if requested in aliases:
            exact_matches.append(path)
    if not exact_matches:
        suffix_matches = [
            path for path in label_paths
            if path.stem.lower().endswith("_" + requested)
        ]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
        if len(suffix_matches) > 1:
            raise ValueError(
                f"Course key {course_key!r} is ambiguous: "
                + ", ".join(path.stem for path in suffix_matches)
            )
        raise FileNotFoundError(f"No label JSON found for course key {course_key!r}")
    if len(exact_matches) > 1:
        raise ValueError(
            f"Course key {course_key!r} is ambiguous: "
            + ", ".join(path.stem for path in exact_matches)
        )
    return exact_matches[0]


def _parse_raw_responses(raw_path):
    raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
    raw_items = raw_data if isinstance(raw_data, list) else [raw_data]
    responses = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        response_json = item.get("response_json")
        if isinstance(response_json, str):
            response = json.loads(response_json)
        else:
            response = response_json
        if isinstance(response, dict):
            responses.append(response)
    return responses


def _raw_child_visual_text(child):
    if not isinstance(child, dict):
        return None
    band_id = child.get("band_id")
    visual_text = child.get("visual_text")
    if isinstance(band_id, str) and isinstance(visual_text, str):
        return band_id, visual_text
    return None


def _collect_parent_jobs(responses):
    jobs = {}
    visual_text_by_band_id = {}
    for response in responses:
        decompositions = response.get("decompositions")
        if not isinstance(decompositions, list):
            continue
        for decomposition in decompositions:
            if not isinstance(decomposition, dict):
                continue
            parent_id = decomposition.get("parent_band_id")
            tex_block_id = decomposition.get("tex_block_id")
            if not isinstance(parent_id, str) or not isinstance(tex_block_id, str):
                continue
            job = jobs.setdefault(
                (parent_id, tex_block_id),
                {"parent_id": parent_id, "tex_block_id": tex_block_id, "visual_text": {}},
            )
            for child in decomposition.get("children") or []:
                visual_entry = _raw_child_visual_text(child)
                if visual_entry:
                    child_id, visual_text = visual_entry
                    job["visual_text"].setdefault(child_id, visual_text)
                    visual_text_by_band_id.setdefault(child_id, visual_text)
            for child in decomposition.get("unmapped") or []:
                visual_entry = _raw_child_visual_text(child)
                if visual_entry:
                    child_id, visual_text = visual_entry
                    job["visual_text"].setdefault(child_id, visual_text)
                    visual_text_by_band_id.setdefault(child_id, visual_text)
    return list(jobs.values()), visual_text_by_band_id


def _usable_band_text(value, normalize_literal):
    return (
        isinstance(value, str)
        and bool(normalize_literal(value))
        and normalize_literal(value).upper() != "PENDING"
    )


def _child_centers(child_ids, bands_by_id):
    centers = {}
    for child_id in child_ids:
        bbox = bands_by_id.get(child_id, {}).get("bbox")
        if (
            isinstance(bbox, list)
            and len(bbox) == 4
            and all(isinstance(value, (int, float)) for value in bbox)
        ):
            centers[child_id] = (
                (bbox[0] + bbox[2]) / 2,
                (bbox[1] + bbox[3]) / 2,
            )
    return centers


def _has_non_pending_target(band):
    target = band.get("target_latex")
    return (
        isinstance(target, str)
        and bool(target.strip())
        and target.strip().upper() != "PENDING"
    )


def _candidate_details(match, source_nodes):
    return [
        {
            "index": index,
            "node_name": source_nodes[index]["node_name"],
            "literal_text": source_nodes[index]["literal_text"],
            "command": source_nodes[index]["command"],
        }
        for index in match.get("candidate_indices", [])
        if isinstance(index, int) and 0 <= index < len(source_nodes)
    ]


def _process_course(label_path, dry_run, matcher):
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    bands = labels.get("bands")
    tex_blocks = labels.get("tex_blocks")
    if not isinstance(bands, list) or not isinstance(tex_blocks, list):
        raise ValueError(f"{label_path}: expected bands and tex_blocks arrays")

    raw_path = label_path.with_name(f"{label_path.stem}_gpt_decomp_raw.json")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Matching raw response file not found: {raw_path}")

    responses = _parse_raw_responses(raw_path)
    jobs, visual_text_by_band_id = _collect_parent_jobs(responses)
    bands_by_id = {
        band["id"]: band
        for band in bands
        if isinstance(band, dict) and isinstance(band.get("id"), str)
    }
    blocks_by_id = {
        block["id"]: block
        for block in tex_blocks
        if isinstance(block, dict) and isinstance(block.get("id"), str)
    }
    plans = []

    for job in jobs:
        parent_id = job["parent_id"]
        tex_block_id = job["tex_block_id"]
        parent = bands_by_id.get(parent_id, {})
        contained_ids = parent.get("contained_band_ids") or []
        if not isinstance(contained_ids, list):
            contained_ids = []
        child_ids = list(dict.fromkeys([
            *job["visual_text"].keys(),
            *[
                child_id for child_id in contained_ids
                if isinstance(child_id, str)
            ],
        ]))
        child_ids = [child_id for child_id in child_ids if child_id in bands_by_id]
        source_block = blocks_by_id.get(tex_block_id)
        source_nodes = (
            matcher["_tikz_node_commands"](source_block.get("text", ""))
            if isinstance(source_block, dict)
            and isinstance(source_block.get("text"), str)
            else []
        )
        missing_source = source_block is None or not isinstance(
            source_block.get("text") if isinstance(source_block, dict) else None,
            str,
        )
        child_matches = {}
        child_texts = {}
        for child_id in child_ids:
            band_text = bands_by_id[child_id].get("text")
            if _usable_band_text(band_text, matcher["_normalize_tikz_literal"]):
                child_texts[child_id] = band_text
            else:
                child_texts[child_id] = (
                    job["visual_text"].get(child_id)
                    or visual_text_by_band_id.get(child_id)
                )
            child_matches[child_id] = (
                {
                    "status": "no_source_block",
                    "reason": f"Source TeX block {tex_block_id!r} is unavailable.",
                    "candidate_indices": [],
                }
                if missing_source
                else matcher["_match_tikz_child_text"](
                    child_texts[child_id],
                    source_nodes,
                )
            )

        if not missing_source:
            matcher["_resolve_child_node_assignments"](
                child_matches,
                _child_centers(child_ids, bands_by_id),
                source_nodes,
            )

        children = []
        for child_id in child_ids:
            band = bands_by_id[child_id]
            match = child_matches[child_id]
            status = match.get("status", "no_match")
            previous_target_exists = _has_non_pending_target(band)
            if status == "matched":
                action = "kept" if previous_target_exists else "would_set"
                if not previous_target_exists:
                    plans.append({
                        "band_id": child_id,
                        "parent_id": parent_id,
                        "tex_block_id": tex_block_id,
                        "target_latex": match["command"],
                        "result": None,
                    })
            else:
                action = "unchanged"
            candidates = _candidate_details(match, source_nodes)
            result = {
                "band_id": child_id,
                "parent_id": parent_id,
                "tex_block_id": tex_block_id,
                "previous_target_exists": previous_target_exists,
                "status": status,
                "action": action,
                "reason": match.get("reason"),
                "candidates": candidates,
                "child_text_snippet": (
                    child_texts[child_id][:240]
                    if isinstance(child_texts[child_id], str)
                    else None
                ),
            }
            children.append(result)
        plans.append({
            "parent_id": parent_id,
            "tex_block_id": tex_block_id,
            "children": children,
        })

    planned_child_entries = {}
    for plan in plans:
        if "children" not in plan:
            planned_child_entries.setdefault(plan["band_id"], []).append(plan)
    for child_id, entries in planned_child_entries.items():
        distinct_targets = {
            (entry["tex_block_id"], entry["target_latex"])
            for entry in entries
        }
        if len(distinct_targets) <= 1:
            continue
        for entry in entries:
            entry["result"] = "conflict"
        for plan in plans:
            if "children" not in plan:
                continue
            for result in plan["children"]:
                if result["band_id"] == child_id and result["action"] == "would_set":
                    result.update({
                        "status": "ambiguous",
                        "action": "unchanged",
                        "reason": "The child matches different source nodes in multiple parent decompositions.",
                        "candidates": [
                            {
                                "tex_block_id": entry["tex_block_id"],
                                "command": entry["target_latex"],
                            }
                            for entry in entries
                        ],
                    })

    for plan in plans:
        if "children" in plan:
            for result in plan["children"]:
                if (
                    result["action"] == "would_set"
                    and not any(
                        entry.get("band_id") == result["band_id"]
                        and entry.get("result") == "conflict"
                        for entry in plans
                    )
                ):
                    if not dry_run:
                        band = bands_by_id[result["band_id"]]
                        band["target_latex"] = next(
                            entry["target_latex"]
                            for entry in plans
                            if entry.get("band_id") == result["band_id"]
                        )
                        band["target_tex_block_id"] = result["tex_block_id"]

    parent_results = []
    diagnostics = []
    for plan in plans:
        if "children" not in plan:
            continue
        counts = {
            "matched": 0,
            "kept": 0,
            "pending": 0,
            "ambiguous": 0,
            "multi_node": 0,
        }
        for result in plan["children"]:
            status = result["status"]
            if status == "matched":
                category = "kept" if result["action"] == "kept" else "matched"
                counts[category] += 1
            elif status == "ambiguous":
                counts["ambiguous"] += 1
            elif status == "multi_node":
                counts["multi_node"] += 1
            else:
                counts["pending"] += 1
            if status != "matched":
                diagnostics.append({
                    "band_id": result["band_id"],
                    "parent_id": result["parent_id"],
                    "status": status,
                    "reason": result["reason"],
                    "candidates": result["candidates"],
                    "child_text_snippet": result["child_text_snippet"],
                })
        parent_results.append({
            "parent_id": plan["parent_id"],
            "tex_block_id": plan["tex_block_id"],
            "counts": counts,
            "children": plan["children"],
        })

    if not dry_run:
        label_path.write_text(
            json.dumps(labels, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    diagnostics_path = label_path.with_name(
        f"{label_path.stem}_match_diagnostics.json"
    )
    diagnostics_path.write_text(
        json.dumps({
            "course_key": labels.get("course_key"),
            "labels_file": label_path.name,
            "dry_run": dry_run,
            "parents": parent_results,
            "diagnostics": diagnostics,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    _print_course_results(label_path, parent_results, bands_by_id)
    return diagnostics_path


def _print_course_results(label_path, parents, bands_by_id):
    print(f"\n{label_path.stem}")
    for parent in parents:
        print(
            f"\nParent {parent['parent_id']} -> {parent['tex_block_id']} "
            f"(matched {parent['counts']['matched']}, kept {parent['counts']['kept']}, "
            f"pending {parent['counts']['pending']}, "
            f"ambiguous {parent['counts']['ambiguous']}, "
            f"multi_node {parent['counts']['multi_node']})"
        )
        rows = [
            (
                child["band_id"],
                str(child["previous_target_exists"]),
                child["status"],
                child["action"],
            )
            for child in parent["children"]
        ]
        widths = [
            max(len(header), *(len(row[index]) for row in rows))
            if rows else len(header)
            for index, header in enumerate(
                ("child_id", "previous_target_exists", "status", "kept_or_would_set")
            )
        ]
        headers = ("child_id", "previous_target_exists", "status", "kept_or_would_set")
        print("  " + " | ".join(
            header.ljust(widths[index]) for index, header in enumerate(headers)
        ))
        print("  " + "-+-".join("-" * width for width in widths))
        for row in rows:
            print("  " + " | ".join(
                value.ljust(widths[index]) for index, value in enumerate(row)
            ))
        unresolved = [
            child for child in parent["children"]
            if not _has_non_pending_target(bands_by_id[child["band_id"]])
            and child["status"] != "matched"
        ]
        if unresolved:
            print("  Still without a target:")
            for child in unresolved:
                print(
                    f"    {child['band_id']}: {child['status']} — "
                    f"{child['reason'] or 'No deterministic match.'}"
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "course_keys",
        nargs="+",
        help="Course key, label filename stem, or unique suffix such as course_3",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not update label JSON; write diagnostics and print planned changes.",
    )
    args = parser.parse_args(argv)

    label_paths = _course_label_paths()
    resolved_paths = []
    for course_key in args.course_keys:
        path = _resolve_course_path(course_key, label_paths)
        if path not in resolved_paths:
            resolved_paths.append(path)

    from app import (
        _match_tikz_child_text,
        _normalize_tikz_literal,
        _resolve_child_node_assignments,
        _tikz_node_commands,
    )

    matcher = {
        "_match_tikz_child_text": _match_tikz_child_text,
        "_normalize_tikz_literal": _normalize_tikz_literal,
        "_resolve_child_node_assignments": _resolve_child_node_assignments,
        "_tikz_node_commands": _tikz_node_commands,
    }
    for label_path in resolved_paths:
        diagnostics_path = _process_course(label_path, args.dry_run, matcher)
        print(f"Diagnostics: {diagnostics_path}")


if __name__ == "__main__":
    main()
