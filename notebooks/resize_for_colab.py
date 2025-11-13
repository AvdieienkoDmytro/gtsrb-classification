# resize_for_colab.py - Run LOCALLY

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import zipfile

PROCESSED_DIR = Path('../data/processed')
OUTPUT_DIR = Path('../data/processed_96')
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_SIZE = (96, 96)  # Small enough for Colab!

print("Loading data...")
X_train = np.load(PROCESSED_DIR / 'X_train.npy')
X_val = np.load(PROCESSED_DIR / 'X_val.npy')
X_test = np.load(PROCESSED_DIR / 'X_test.npy')
y_train = np.load(PROCESSED_DIR / 'y_train.npy')
y_val = np.load(PROCESSED_DIR / 'y_val.npy')
y_test = np.load(PROCESSED_DIR / 'y_test.npy')

print(f"Original: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")

def resize_dataset(X, target_size=TARGET_SIZE):
    print(f"  Resizing {len(X)} images to {target_size}...")
    X_tensor = torch.FloatTensor(X).permute(0, 3, 1, 2)
    X_resized = F.interpolate(X_tensor, size=target_size, mode='bilinear', align_corners=False)
    X_resized = X_resized.permute(0, 2, 3, 1).numpy()
    return X_resized

print("\nResizing...")
X_train_96 = resize_dataset(X_train)
X_val_96 = resize_dataset(X_val)
X_test_96 = resize_dataset(X_test)

print(f"Resized: Train {X_train_96.shape}, Val {X_val_96.shape}, Test {X_test_96.shape}")

print("\nSaving...")
np.save(OUTPUT_DIR / 'X_train.npy', X_train_96)
np.save(OUTPUT_DIR / 'X_val.npy', X_val_96)
np.save(OUTPUT_DIR / 'X_test.npy', X_test_96)
np.save(OUTPUT_DIR / 'y_train.npy', y_train)
np.save(OUTPUT_DIR / 'y_val.npy', y_val)
np.save(OUTPUT_DIR / 'y_test.npy', y_test)

if (PROCESSED_DIR / 'metadata.pkl').exists():
    import shutil
    shutil.copy(PROCESSED_DIR / 'metadata.pkl', OUTPUT_DIR / 'metadata.pkl')

print("\nCreating zip...")
zip_path = Path('../data/processed_96.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for file in OUTPUT_DIR.glob('*.*'):
        zipf.write(file, file.name)

size_mb = zip_path.stat().st_size / 1024 / 1024
print(f"\n✓ Created {zip_path}")
print(f"✓ Size: {size_mb:.1f} MB")

if size_mb > 5000:
    print("⚠️  WARNING: Still too large for Colab RAM!")
else:
    print("✓ Size is OK for Colab!")