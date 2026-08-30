import json

notebook_path = "/home/mahi/Documents/human_detection/notebooks/rtdetr_training.ipynb"
with open(notebook_path, "r") as f:
    nb = json.load(f)

def to_lines(text):
    return [line + "\n" for line in text.split("\n")[:-1]] + ([text.split("\n")[-1]] if text.split("\n")[-1] else [])

cell_5_text = """# The main folder for our drone human detection project
drone_project_dir = Path("/home/mahi/Documents/human_detection")

# Where the drone images and COCO JSONs live
dataset_dir = drone_project_dir / "data" / "processed"

# Where we will save the YAML "recipe" for TAO
specs_dir = drone_project_dir / "configs"


# Where the trained model checkpoints (the finished dishes) will be saved
results_dir = drone_project_dir / "results"

# Paths to the specific training data
train_dir = dataset_dir / "train"
train_images_dir = train_dir
train_json_file = train_dir / "_annotations.coco.json"

# Paths to the validation data (for the taste test)
val_dir = dataset_dir / "valid"
val_images_dir = val_dir
val_json_file = val_dir / "_annotations.coco.json"

# Paths to the test data
test_dir = dataset_dir / "test"
test_images_dir = test_dir
test_json_file = test_dir / "_annotations.coco.json"

# Create these folders if they don't exist yet!
for folder in [dataset_dir, specs_dir, results_dir, train_dir, val_dir, test_dir, train_images_dir, val_images_dir, test_images_dir]:
    folder.mkdir(parents=True, exist_ok=True)

print("Project is set up at:", drone_project_dir)"""

cell_6_text = """# A list of the critical files we need before we can train
critical_paths = {
    "Drone Training Images": train_images_dir,
    "Drone Training Annotations": train_json_file,
    "Drone Validation Images": val_images_dir,
    "Drone Validation Annotations": val_json_file,
    "Drone Testing Images": test_images_dir,
    "Drone Testing Annotations": test_json_file,
}

print("Checking for ingredients...")
for name, path in critical_paths.items():
    if path.exists():
        print(f"✓ Found: {name}")
    else:
        print(f"✗ MISSING: {name} (Expected at {path})")"""

cell_12_text = """# This is the YAML configuration dictionary
tao_training_recipe = {
    "model": {
        "backbone": "resnet_50", # Using a smaller, faster backbone for our drone task
        "train_backbone": True   # We want to fine-tune the whole model
    },
    "dataset": {
        "train_data_sources": [{
            "image_dir": str(train_images_dir),
            "json_file": str(train_json_file)
        }],
        "val_data_sources": {
            "image_dir": str(val_images_dir),
            "json_file": str(val_json_file)
        },

        "test_data_sources": {
            "image_dir": str(test_images_dir),
            "json_file": str(test_json_file)
        },
        "infer_data_sources": {
            "image_dir": [str(val_images_dir)],
            "classmap": "/home/mahi/Documents/human_detection/configs/classmap.txt"
        },
        
        "num_classes": total_classes_to_detect,
        "batch_size": 2, # Start small to avoid running out of GPU memory
        "workers": 4,    # Number of CPU cores to use for loading images
        "dataset_type": "serialized", # Crucial! Prevents RAM explosion for COCO datasets
        "augmentation": {
            "train_spatial_size": [640, 640], # Resize drone images to 640x640 during training
            "eval_spatial_size": [640, 640]
        }
    },
    "train": {
        "num_epochs": 20, # Train for 30 full passes over the dataset
        "checkpoint_interval": 1, # Save a model every 1 epoch
        "validation_interval": 1, # Test the model every 1 epoch
        "precision": "fp16",      # Use 16-bit math for faster training on NVIDIA GPUs
        "num_gpus": 1,
        "gpu_ids": [0],
        "activation_checkpoint": True,
        "optim": {
            "optimizer": "AdamW",
            "lr": 0.0002,           # Main learning rate
            "lr_backbone": 0.00002, # Lower learning rate for the pretrained backbone
            "weight_decay": 0.0001
        }
    }
}

# The file where we will save this recipe
yaml_spec_file = specs_dir / "rtdetr_drone_human_train.yaml"

# Write the dictionary out as a YAML file
with open(yaml_spec_file, "w") as file:
    yaml.safe_dump(tao_training_recipe, file, sort_keys=False)

print(f"✓ Custom TAO recipe saved to: {yaml_spec_file}")"""

# Find the cells and inject
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "markdown":
        source = "".join(cell.get("source", []))
        if "# 2. Project Path Configuration" in source:
            nb["cells"][i+1]["source"] = to_lines(cell_5_text)
        elif "# 3. Dataset Verification" in source:
            nb["cells"][i+1]["source"] = to_lines(cell_6_text)
        elif "# 8. Training Specification Configuration" in source:
            nb["cells"][i+1]["source"] = to_lines(cell_12_text)

with open(notebook_path, "w") as f:
    json.dump(nb, f, indent=2)

print("Repair complete!")
