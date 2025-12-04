import os, pathlib, shutil, random

# Define the base directories
base_dir = pathlib.Path("aclImdb")
val_dir = base_dir / "val"
train_dir = base_dir / "train"

# Create validation directories if they don't exist
for category in ("neg", "pos"):
    os.makedirs(val_dir / category, exist_ok=True)

    # List and shuffle the files in the training directory
    files = os.listdir(train_dir / category)
    random.Random(1337).shuffle(files)

    # Sample 1000 files for validation
    val_files = files[:1024]

    # Move the sampled files to the validation directory
    for fname in val_files:
        shutil.move(train_dir / category / fname, val_dir / category / fname)

    # Keep only 1000 files in the training directory
    remaining_files = files[1024:2048]
    for fname in files[2048:]:
        os.remove(train_dir / category / fname)

    # Ensure the remaining 1000 files are retained in the training directory
    for fname in remaining_files:
        shutil.move(train_dir / category / fname, train_dir / category / fname)