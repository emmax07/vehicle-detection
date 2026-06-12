import logging
import numpy as np
import cv2
from typing import Dict, Any, List
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("VehiclePipeline")

class ProductionVehicleScanner:
    def __init__(self, detector_model: str, classifier_model: str, batch_size: int = 4):
        try:
            logger.info("Initializing ONNX Processing Engines...")
            
            # EXPLICITLY DEFINE THE TASKS HERE:
            self.detector = YOLO(detector_model, task="detect")
            self.classifier = YOLO(classifier_model, task="classify")
            
            self.batch_size = batch_size
        except Exception as e:
            logger.critical(f"Failed to load ONNX weights: {e}")
            raise RuntimeError(e)

    def _bytes_to_numpy(self, image_bytes: bytes) -> np.ndarray:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image bytes provided.")
        return img

    def process_frame(self, raw_image_bytes: bytes) -> Dict[str, Any]:
        try:
            frame = self._bytes_to_numpy(raw_image_bytes)
            h, w, _ = frame.shape
            
            # Stage 1: Fast Object Detection
            detections = self.detector(frame, verbose=False, stream=True)
            
            cropped_vehicles: List[np.ndarray] = []
            bounding_boxes: List[List[int]] = []

            for result in detections:
                for box in result.boxes:
                    # COCO dataset: Class 2 is 'car', Class 7 is 'truck'
                    if int(box.cls[0]) in [2, 7]:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

                        cropped_car = frame[y1:y2, x1:x2]
                        if cropped_car.size > 0:
                            cropped_car = cv2.resize(cropped_car, (224, 224))
                            cropped_vehicles.append(cropped_car)
                            bounding_boxes.append([x1, y1, x2, y2])

            if not cropped_vehicles:
                return {"status": "Success", "vehicles_detected": 0, "predictions": []}

            # Stage 2: Batch Classification 
            predictions = []
            for i in range(0, len(cropped_vehicles), self.batch_size):
                batch_crops = cropped_vehicles[i:i + self.batch_size]
                batch_boxes = bounding_boxes[i:i + self.batch_size]
                
                cls_results = self.classifier(batch_crops, verbose=False)

                for idx, res in enumerate(cls_results):
                    top_idx = res.probs.top1
                    label = res.names[top_idx]
                    confidence = float(res.probs.top1conf.item())

                    # Parses strings like "honda-civic-2022" 
                    label_parts = label.replace("_", "-").split("-")
                    predictions.append({
                        "make": label_parts[0].capitalize() if len(label_parts) > 0 else "Unknown",
                        "model": label_parts[1].upper() if len(label_parts) > 1 else "Unknown",
                        "year": label_parts[2] if len(label_parts) > 2 else "N/A",
                        "confidence": round(confidence, 4),
                        "bbox": batch_boxes[idx]
                    })

            return {
                "status": "Success",
                "vehicles_detected": len(predictions),
                "predictions": predictions
            }

        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            return {"status": "Error", "message": str(e)}