import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

# Set a fixed seed so the split is exactly reproducible if run multiple times
random.seed(42)

def get_group_id(filename):
    """
    Extracts the base name of the image to group burst photos together.
    e.g. 'IMG20250505120759_BURST007.jpg' -> 'IMG20250505120759'
    """
    if "_BURST" in filename:
        return filename.split("_BURST")[0]
    return Path(filename).stem

def main():
    base_dir = Path("/home/mahi/Documents/human_detection")
    raw_dir = base_dir / "data/raw"
    processed_dir = base_dir / "data/processed"
    
    json_path = raw_dir / "annotations/instances_default.json"
    images_dir = raw_dir / "CUSTOM-DATASET-NIDAR"
    
    print("Loading raw COCO JSON...")
    with open(json_path, 'r') as f:
        coco = json.load(f)
        
    # 1. Group images by their capture group
    groups = defaultdict(list)
    for img in coco['images']:
        groups[get_group_id(img['file_name'])].append(img)
        
    group_ids = list(groups.keys())
    print(f"Found {len(group_ids)} unique video/burst groups across {len(coco['images'])} total images.")
    
    # 2. Shuffle groups
    random.shuffle(group_ids)
    
    # 3. Calculate 80% Train, 10% Val, 10% Test split based on GROUPS
    n = len(group_ids)
    train_idx = int(0.8 * n)
    val_idx = int(0.9 * n)
    
    splits = {
        'train': group_ids[:train_idx],
        'val': group_ids[train_idx:val_idx],
        'test': group_ids[val_idx:]
    }
    
    # 4. Map each physical image ID to its new split
    img_id_to_split = {}
    for split_name, g_ids in splits.items():
        for g_id in g_ids:
            for img in groups[g_id]:
                img_id_to_split[img['id']] = split_name
                
    # 5. Initialize the 3 new COCO JSON structures
    new_coco = {
        split: {
            "info": coco.get("info", {}),
            "licenses": coco.get("licenses", []),
            "categories": coco.get("categories", []),
            "images": [],
            "annotations": []
        } for split in splits
    }
    
    print("\nCopying images to train/val/test folders...")
    # 6. Filter images and copy files
    missing_count = 0
    for img in coco['images']:
        split = img_id_to_split.get(img['id'])
        if split:
            new_coco[split]['images'].append(img)
            
            src = images_dir / img['file_name']
            dst = processed_dir / split / "images" / img['file_name']
            
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            else:
                print(f"Warning: Missing image file - {src.name}")
                missing_count += 1
                
    if missing_count > 0:
        print(f"Total missing physical images: {missing_count}")
                
    # 7. Filter annotations
    print("Filtering bounding boxes...")
    for ann in coco.get('annotations', []):
        split = img_id_to_split.get(ann['image_id'])
        if split:
            new_coco[split]['annotations'].append(ann)
            
    # 8. Save the JSONs
    print("\nFinal Dataset Split Results:")
    for split in splits:
        out_json = processed_dir / split / "annotations.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        
        with open(out_json, 'w') as f:
            json.dump(new_coco[split], f)
            
        img_count = len(new_coco[split]['images'])
        ann_count = len(new_coco[split]['annotations'])
        print(f" - {split.upper()}: {img_count} images | {ann_count} bounding boxes")
        
    print("\n✓ Dataset splitting complete! Your project is ready for training.")

if __name__ == "__main__":
    main()
