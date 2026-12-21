import contextlib
import json
import os
import sys

from PIL import Image
from kraken.configs import SegmentationInferenceConfig
from kraken.tasks import SegmentationTaskModel


def main(image_path):
    model_path = os.environ.get("KRAKEN_MODEL")
    with contextlib.redirect_stdout(sys.stderr):
        model = SegmentationTaskModel.load_model(model_path)
        with Image.open(image_path) as source:
            image = source.convert("L")
        segmentation = model.predict(image, SegmentationInferenceConfig())
        lines = segmentation.to_bbox().lines

    detections = [
        {"bbox": [int(value) for value in line.bbox], "class_name": "text"}
        for line in lines
    ]
    print(json.dumps({"detections": detections, "model": model_path or "default"}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: kraken_worker.py IMAGE_PATH")
    main(sys.argv[1])
