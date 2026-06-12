from fastapi import FastAPI, UploadFile, File, HTTPException
from vehicle_pipeline import ProductionVehicleScanner
import uvicorn

app = FastAPI(title="Enterprise Vehicle MMR Recognition Service")

# Global initialization of the scanner using our compiled models
# Batch size can be tweaked depending on your production GPU/CPU capabilities
try:
    scanner = ProductionVehicleScanner(
        detector_model="models/yolov8n.onnx",
        classifier_model="models/yolov8n-cls.onnx",
        batch_size=4
    )
except RuntimeError:
    raise SystemExit("Pipeline models failed to initialize. Did you run export_models.py?")

@app.post("/api/v1/scan")
async def scan_vehicle(file: UploadFile = File(...)):
    # Basic mime-type guard
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")
        
    # Read the incoming file directly into memory buffer (asynchronous non-blocking)
    image_bytes = await file.read()
    
    # Process through our non-blocking pipeline engine
    result = scanner.process_frame(image_bytes)
    
    if result["status"] == "Error":
        raise HTTPException(status_code=500, detail=result["message"])
        
    return result

if __name__ == "__main__":
    # Start the production web server locally on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)