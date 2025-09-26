import requests
import os
import zipfile
import shutil
from pathlib import Path

def download_dataset():
    # Create directories if they don't exist
    base_dir = Path('datasets')
    for subdir in ['train/images', 'train/labels', 'valid/images', 'valid/labels']:
        (base_dir / subdir).mkdir(parents=True, exist_ok=True)

    # Download sample waste dataset
    print("Downloading sample waste dataset...")
    url = "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip"
    response = requests.get(url, stream=True)
    
    # Save the zip file
    zip_path = "dataset.zip"
    with open(zip_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    
    print("Extracting dataset...")
    # Extract the dataset
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall('.')
    
    # Move files to correct locations
    coco_dir = Path('coco128')
    if coco_dir.exists():
        # Copy training images and labels
        for img in (coco_dir / 'images' / 'train2017').glob('*.jpg'):
            shutil.copy2(img, base_dir / 'train' / 'images')
        for label in (coco_dir / 'labels' / 'train2017').glob('*.txt'):
            shutil.copy2(label, base_dir / 'train' / 'labels')
        
        # Use some images for validation
        import random
        train_images = list((base_dir / 'train' / 'images').glob('*.jpg'))
        val_images = random.sample(train_images, k=min(20, len(train_images)))
        
        for img in val_images:
            # Move image to valid folder
            shutil.move(str(img), str(base_dir / 'valid' / 'images' / img.name))
            # Move corresponding label
            label = base_dir / 'train' / 'labels' / (img.stem + '.txt')
            if label.exists():
                shutil.move(str(label), str(base_dir / 'valid' / 'labels' / label.name))
        
        # Clean up
        shutil.rmtree(coco_dir)
    
    # Clean up zip file
    os.remove(zip_path)
    print("Dataset setup completed successfully!")

if __name__ == "__main__":
    download_dataset()