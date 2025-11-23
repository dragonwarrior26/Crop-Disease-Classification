import kagglehub
import os
import shutil

# Download latest version
print("Downloading dataset...")
path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
print("Path to dataset files:", path)

# Define target directory
target_dir = "./dataset/PlantVillage/color"

# Create target directory if it doesn't exist
if not os.path.exists(target_dir):
    os.makedirs(target_dir)

# The dataset structure usually has 'plantvillage dataset/color' or similar inside.
# Let's list the downloaded path to see what we have
print(f"Listing contents of {path}:")
for root, dirs, files in os.walk(path):
    level = root.replace(path, '').count(os.sep)
    indent = ' ' * 4 * (level)
    print(f'{indent}{os.path.basename(root)}/')
    subindent = ' ' * 4 * (level + 1)
    # Limit file listing
    if len(files) > 5:
         print(f'{subindent} ... {len(files)} files ...')
    else:
        for f in files:
            print(f'{subindent}{f}')

# Attempt to find the 'color' folder or the root of images
# Based on previous context, we expect 'plantvillage dataset/color'
# We will try to move the contents to ./dataset/PlantVillage/color

source_color_dir = None
for root, dirs, files in os.walk(path):
    if os.path.basename(root) == 'color':
        source_color_dir = root
        break

if source_color_dir:
    print(f"Found 'color' directory at: {source_color_dir}")
    # Move contents
    print(f"Moving contents to {target_dir}...")
    # We can use shutil.copytree or just move files. 
    # Since we want to be safe, let's copy.
    # Actually, shutil.copytree requires dest to not exist or be empty depending on version.
    # Let's just copy the contents of source_color_dir to target_dir
    
    for item in os.listdir(source_color_dir):
        s = os.path.join(source_color_dir, item)
        d = os.path.join(target_dir, item)
        if os.path.isdir(s):
            if os.path.exists(d):
                shutil.rmtree(d)
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    print("Dataset setup complete.")
else:
    print("Could not find 'color' directory in the downloaded dataset. Please check the structure.")
