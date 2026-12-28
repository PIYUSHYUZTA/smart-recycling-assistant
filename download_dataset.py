from roboflow import Roboflow
import shutil
import os

# Your key comes from your Roboflow account settings. Never write it in this file.
api_key = os.environ.get("ROBOFLOW_API_KEY")
if not api_key:
    raise SystemExit("First set the ROBOFLOW_API_KEY environment variable to your own Roboflow key.")

rf = Roboflow(api_key=api_key)
project = rf.workspace("waste-classification").project("waste-classification-yolov8")
dataset = project.version(1).download("yolov8")

# Source directories from downloaded dataset
src_train_images = "waste-classification-yolov8-1/train/images"
src_train_labels = "waste-classification-yolov8-1/train/labels"
src_valid_images = "waste-classification-yolov8-1/valid/images"
src_valid_labels = "waste-classification-yolov8-1/valid/labels"

# Target directories in our project
target_train_images = "datasets/train/images"
target_train_labels = "datasets/train/labels"
target_valid_images = "datasets/valid/images"
target_valid_labels = "datasets/valid/labels"

# Copy files to appropriate directories
def copy_files(src_dir, target_dir):
    if os.path.exists(src_dir):
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
        for file in os.listdir(src_dir):
            src_file = os.path.join(src_dir, file)
            target_file = os.path.join(target_dir, file)
            shutil.copy2(src_file, target_file)
        print(f"Copied files from {src_dir} to {target_dir}")

# Copy all files
copy_files(src_train_images, target_train_images)
copy_files(src_train_labels, target_train_labels)
copy_files(src_valid_images, target_valid_images)
copy_files(src_valid_labels, target_valid_labels)

print("Dataset download and setup complete!")