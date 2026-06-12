import os
import requests
import json
import time

def scan_entire_folder(folder_path: str = "images"):
    url = "http://127.0.0.1:8000/api/v1/scan"
    
    # Check if the folder exists before proceeding
    if not os.path.exists(folder_path):
        print(f"Error: The directory '{folder_path}' does not exist.")
        return

    # Filter for standard image file extensions (case-insensitive)
    valid_extensions = (".jpg", ".jpeg", ".png", ".webp")
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]

    if not image_files:
        print(f"No valid images found inside the '{folder_path}' directory.")
        return

    print(f"Found {len(image_files)} image(s) to process inside '{folder_path}'.")
    print("=" * 50)

    # Loop through each image file found in the folder
    for filename in image_files:
        # Read the file from disk
        full_image_path = os.path.join(folder_path, filename)
        
        start_time = time.time()
        
        try:
            with open(full_image_path, "rb") as img:
                # Format the multipart form-data payload safely
                files = {
                    "file": (filename, img, "image/jpeg")
                }
                
                print(f"Scanning: {filename}...", end="", flush=True)
                response = requests.post(url, files=files)
                
            elapsed_time = round(time.time() - start_time, 2)
            
            if response.status_code == 200:
                result = response.json()
                print(f" Done! ({elapsed_time}s)")
                
                # Format and print the predictions cleanly
                if result.get("vehicles_detected", 0) > 0:
                    for idx, pred in enumerate(result["predictions"], 1):
                        print(f"  └─ Vehicle #{idx}: {pred['make']} {pred['model']} ({pred['year']}) | Conf: {pred['confidence']*100:.1f}%")
                else:
                    print("  └─ No vehicles detected in this image.")
            else:
                print(f" Failed! Server returned Status Code {response.status_code}")
                print(f"  └─ Response: {response.text}")
                
        except Exception as e:
            print(f" Error processing {filename}: {e}")
            
        print("-" * 50)

if __name__ == "__main__":
    scan_entire_folder("images")