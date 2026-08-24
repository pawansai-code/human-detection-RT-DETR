import json
import os
from pathlib import Path

def main():
    print("Scanning for the best model checkpoint...")
    
    train_dir = Path("/home/mahi/Documents/human_detection/results/resnet50_baseline/train")
    status_file = train_dir / "status.json"
    
    if not status_file.exists():
        print(f"Error: {status_file} not found. Please ensure training has started.")
        return
        
    epoch_scores = {}
    
    # 1. Parse the status.json to find the val_mAP for all epochs
    with open(status_file, "r") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if "epoch" in data and "kpi" in data:
                    kpi = data["kpi"]
                    epoch = data["epoch"]
                    
                    if "val_mAP" in kpi:
                        epoch_scores[epoch] = float(kpi["val_mAP"])
            except json.JSONDecodeError:
                pass
                
    if not epoch_scores:
        print("No validation mAP scores found in status.json yet.")
        return
        
    # Sort epochs by score descending
    sorted_epochs = sorted(epoch_scores.items(), key=lambda x: x[1], reverse=True)
    top_10 = sorted_epochs[:10]
    
    print(f"✓ Found top {len(top_10)} models!")
    top_10_names = [f"model_epoch_{epoch:03d}.pth" for epoch, score in top_10]
    
    for epoch, score in top_10:
        print(f"  - Epoch {epoch}: val_mAP = {score:.4f}")
    
    # 2. Cleanup other checkpoints
    deleted_count = 0
    saved_space = 0
    
    for pth_file in train_dir.glob("model_epoch_*.pth"):
        if pth_file.name not in top_10_names:
            try:
                file_size = pth_file.stat().st_size
                pth_file.unlink()
                deleted_count += 1
                saved_space += file_size
            except Exception as e:
                print(f"Could not delete {pth_file.name}: {e}")
                
    if deleted_count > 0:
        saved_mb = saved_space / (1024 * 1024)
        print(f"\\n✓ Cleaned up {deleted_count} useless checkpoint(s).")
        print(f"✓ Freed {saved_mb:.2f} MB of disk space!")
    else:
        print("\\nNo extra checkpoints found to delete.")

if __name__ == "__main__":
    main()
