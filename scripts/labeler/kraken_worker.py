import sys
import json
from PIL import Image
from kraken.tasks import SegmentationTaskModel
from kraken.configs import SegmentationInferenceConfig

def main(image_path):
    model = SegmentationTaskModel.load_model()
    image = Image.open(image_path).convert('L')
    
    config = SegmentationInferenceConfig()
    segmentation = model.predict(image, config)
    
    bbox_segmentation = segmentation.to_bbox()
    
    boxes = []
    for line in bbox_segmentation.lines:
        boxes.append([int(c) for c in line.bbox])
        
    print(json.dumps(boxes))

if __name__ == "__main__":
    main(sys.argv[1])