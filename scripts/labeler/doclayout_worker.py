import argparse
import json
import sys

from doclayout_yolo import YOLOv10
from huggingface_hub import hf_hub_download
from PIL import Image
import torch


_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        weights = hf_hub_download(
            repo_id="Hukyl/doclayout-yolov10-rukopys",
            filename="weights/best.pt",
        )
        _MODEL = YOLOv10(weights)
    return _MODEL


def tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    step = max(1, int(tile_size * (1 - overlap)))
    starts = list(range(0, length - tile_size + 1, step))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def box_iou(box_a, box_b):
    x0 = max(box_a[0], box_b[0])
    y0 = max(box_a[1], box_b[1])
    x1 = min(box_a[2], box_b[2])
    y1 = min(box_a[3], box_b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    return intersection / max(area_a + area_b - intersection, 1e-6)


def deduplicate_tile_detections(detections, iou_threshold=0.55):
    retained = []
    for candidate in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        duplicate = any(
            candidate["class_id"] == existing["class_id"]
            and candidate["tile_id"] != existing["tile_id"]
            and box_iou(candidate["bbox"], existing["bbox"]) >= iou_threshold
            for existing in retained
        )
        if not duplicate:
            retained.append(candidate)
    return retained


def deduplicate_cross_class_detections(detections, iou_threshold=0.85):
    retained = []
    for candidate in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        duplicate = any(
            candidate["class_id"] != existing["class_id"]
            and box_iou(candidate["bbox"], existing["bbox"]) >= iou_threshold
            for existing in retained
        )
        if not duplicate:
            retained.append(candidate)
    return retained


def predict_image(model, source, offset, tile_id, img_size):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    results = model.predict(
        source,
        imgsz=img_size,
        conf=0.25,
        iou=0.45,
        device=device,
        verbose=False,
    )
    detections = []
    for result in results:
        for box, class_id, confidence in zip(
            result.boxes.xyxy, result.boxes.cls, result.boxes.conf
        ):
            x0, y0, x1, y1 = box.tolist()
            class_number = int(class_id)
            detections.append({
                "bbox": [
                    x0 + offset[0],
                    y0 + offset[1],
                    x1 + offset[0],
                    y1 + offset[1],
                ],
                "class_id": class_number,
                "class_name": model.names[class_number],
                "confidence": float(confidence),
                "tile_id": tile_id,
            })
    return detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--strategy", choices=("full", "tiled"), default="full")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.25)
    args = parser.parse_args()
    if args.tile_size <= 0 or not 0 <= args.overlap < 1:
        parser.error("tile-size must be positive and overlap must be in [0, 1)")

    model = get_model()
    if args.strategy == "full":
        detections = predict_image(model, args.image_path, (0, 0), "full", 1024)
        with Image.open(args.image_path) as image:
            image_size = image.size
    else:
        with Image.open(args.image_path) as source:
            image = source.convert("RGB")
        image_size = image.size
        detections = []
        tile_number = 0
        for y in tile_starts(image.height, args.tile_size, args.overlap):
            for x in tile_starts(image.width, args.tile_size, args.overlap):
                tile = image.crop((
                    x,
                    y,
                    min(x + args.tile_size, image.width),
                    min(y + args.tile_size, image.height),
                ))
                detections.extend(
                    predict_image(model, tile, (x, y), f"tile_{tile_number}", 1024)
                )
                tile_number += 1
        detections = deduplicate_tile_detections(detections)

    detections = deduplicate_cross_class_detections(detections)

    class_names = [
        {"class_id": int(class_id), "class_name": str(class_name)}
        for class_id, class_name in model.names.items()
    ]
    print(json.dumps({
        "strategy": args.strategy,
        "image_size": image_size,
        "class_names": class_names,
        "detections": detections,
    }))


if __name__ == "__main__":
    main()
