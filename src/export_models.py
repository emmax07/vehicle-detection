import os
from ultralytics import YOLO

def export_pipeline_models():
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    
    print("Converting Stage 1 Detector to ONNX...")
    detector = YOLO("yolov8n.pt")  
    detector.export(format="onnx", dynamic=True, exist_ok=True)
    
    # os.replace will automatically overwrite the file if it already exists
    os.replace("yolov8n.onnx", "models/yolov8n.onnx")

    print("Converting Stage 2 Classifier to ONNX...")
    classifier = YOLO("yolov8n-cls.pt") 
    classifier.export(format="onnx", dynamic=True)
    
    # Overwrite the old classifier model smoothly
    os.replace("yolov8n-cls.onnx", "models/yolov8n-cls.onnx")
    print("Optimized models successfully compiled and overwritten inside 'models/' directory!")

if __name__ == "__main__":
    export_pipeline_models()