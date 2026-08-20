import cv2
import glob
from pathlib import Path

# Paths
image_dir = Path("/home/mahi/Documents/human_detection/data/processed/test/images")
label_dir = Path("/home/mahi/Documents/human_detection/results/visual_inference/inference/labels")
output_dir = Path("/home/mahi/Documents/human_detection/results/visual_inference/inference/final_drawn_images")

# Create output directory
output_dir.mkdir(parents=True, exist_ok=True)

# Find all label files
label_files = glob.glob(str(label_dir / "*.txt"))

count = 0
for label_file in label_files:
    # Read the text file
    with open(label_file, "r") as f:
        lines = f.readlines()
        
    if not lines:
        continue # Skip if no detections
        
    # Find matching image
    img_name = Path(label_file).stem + ".jpg"
    img_path = image_dir / img_name
    
    if not img_path.exists():
        continue
        
    # Read image
    img = cv2.imread(str(img_path))
    if img is None:
        continue
        
    # Draw each box
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 15:
            class_name = parts[1] # "Survivor"
            x1 = int(float(parts[5]))
            y1 = int(float(parts[6]))
            x2 = int(float(parts[7]))
            y2 = int(float(parts[8]))
            confidence = float(parts[15])
            
            # Draw bright red rectangle (BGR format) with thickness 8
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 8)
            
            # Add label text
            label_text = f"{class_name} {confidence:.2f}"
            cv2.putText(img, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            
    # Save the annotated image
    out_path = output_dir / img_name
    cv2.imwrite(str(out_path), img)
    count += 1

print(f"Successfully drew bounding boxes on {count} images!")
print(f"Saved to: {output_dir}")
