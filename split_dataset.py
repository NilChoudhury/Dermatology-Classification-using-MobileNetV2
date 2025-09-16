#!/usr/bin/env python3
"""
Dataset splitting utility for balanced train/val/test split
Splits dataset into 70% train, 15% val, 15% test with balanced classes
"""

import os
import shutil
import random
from collections import defaultdict
import sys

# Add src to path
sys.path.append('src')
import config

def create_balanced_split(source_dir='data_preprocessed', target_dir='data_balanced'):
    """
    Create balanced train/val/test split (70%/15%/15%)
    
    Args:
        source_dir: Source directory with original data
        target_dir: Target directory for balanced split
    """
    
    print("=" * 60)
    print("CREATING BALANCED DATASET SPLIT")
    print("=" * 60)
    print("Split: 70% Train, 15% Validation, 15% Test")
    print("=" * 60)
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Create target directory structure
    os.makedirs(target_dir, exist_ok=True)
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(target_dir, split), exist_ok=True)
        for class_name in config.CLASS_NAMES:
            os.makedirs(os.path.join(target_dir, split, class_name), exist_ok=True)
    
    # Track statistics
    total_images = 0
    split_stats = defaultdict(lambda: defaultdict(int))
    
    print("Processing classes...")
    
    for class_name in config.CLASS_NAMES:
        print(f"\nProcessing {class_name}...")
        
        # Collect all images from train, val, test directories
        all_class_images = []
        
        for split in ['train', 'val', 'test']:
            class_dir = os.path.join(source_dir, split, class_name)
            if os.path.exists(class_dir):
                # Get all image files from this split
                for file in os.listdir(class_dir):
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                        all_class_images.append((file, split))  # Store original split info
        
        if not all_class_images:
            print(f"  ⚠️  Warning: No images found for {class_name}, skipping...")
            continue
        
        # Shuffle images for random distribution
        random.shuffle(all_class_images)
        
        # Calculate split sizes
        total_class_images = len(all_class_images)
        train_size = int(total_class_images * 0.70)
        val_size = int(total_class_images * 0.15)
        test_size = total_class_images - train_size - val_size  # Remaining goes to test
        
        print(f"  Total images: {total_class_images}")
        print(f"  Train: {train_size} ({train_size/total_class_images*100:.1f}%)")
        print(f"  Val: {val_size} ({val_size/total_class_images*100:.1f}%)")
        print(f"  Test: {test_size} ({test_size/total_class_images*100:.1f}%)")
        
        # Split images
        train_images = all_class_images[:train_size]
        val_images = all_class_images[train_size:train_size + val_size]
        test_images = all_class_images[train_size + val_size:]
        
        # Copy images to respective directories
        for split, images in [('train', train_images), ('val', val_images), ('test', test_images)]:
            for img_file, original_split in images:
                # Find source path in original data
                src_path = None
                for orig_split in ['train', 'val', 'test']:
                    potential_path = os.path.join(source_dir, orig_split, class_name, img_file)
                    if os.path.exists(potential_path):
                        src_path = potential_path
                        break
                
                if src_path:
                    dst_path = os.path.join(target_dir, split, class_name, img_file)
                    shutil.copy2(src_path, dst_path)
                    split_stats[split][class_name] += 1
        
        total_images += total_class_images
    
    # Print summary
    print("\n" + "=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)
    
    total_train = sum(split_stats['train'].values())
    total_val = sum(split_stats['val'].values())
    total_test = sum(split_stats['test'].values())
    
    print(f"Total images processed: {total_images}")
    print(f"Train: {total_train} ({total_train/total_images*100:.1f}%)")
    print(f"Validation: {total_val} ({total_val/total_images*100:.1f}%)")
    print(f"Test: {total_test} ({total_test/total_images*100:.1f}%)")
    
    print("\nPer-class distribution:")
    print("-" * 60)
    print(f"{'Class':<15} {'Train':<8} {'Val':<8} {'Test':<8} {'Total':<8}")
    print("-" * 60)
    
    for class_name in config.CLASS_NAMES:
        train_count = split_stats['train'][class_name]
        val_count = split_stats['val'][class_name]
        test_count = split_stats['test'][class_name]
        class_total = train_count + val_count + test_count
        
        if class_total > 0:
            print(f"{class_name:<15} {train_count:<8} {val_count:<8} {test_count:<8} {class_total:<8}")
    
    print("-" * 60)
    
    # Check balance
    print("\nBalance check:")
    train_counts = list(split_stats['train'].values())
    val_counts = list(split_stats['val'].values())
    test_counts = list(split_stats['test'].values())
    
    if train_counts:
        train_balance = max(train_counts) / min(train_counts) if min(train_counts) > 0 else float('inf')
        val_balance = max(val_counts) / min(val_counts) if min(val_counts) > 0 else float('inf')
        test_balance = max(test_counts) / min(test_counts) if min(test_counts) > 0 else float('inf')
        
        print(f"Train balance ratio: {train_balance:.2f} (1.0 = perfectly balanced)")
        print(f"Val balance ratio: {val_balance:.2f}")
        print(f"Test balance ratio: {test_balance:.2f}")
        
        if train_balance < 1.5 and val_balance < 1.5 and test_balance < 1.5:
            print("✅ Dataset is well balanced!")
        else:
            print("⚠️  Dataset has some imbalance, but should be acceptable")
    
    print(f"\n✅ Balanced dataset created in: {target_dir}")
    print("=" * 60)
    
    return {
        'total_images': total_images,
        'train_images': total_train,
        'val_images': total_val,
        'test_images': total_test,
        'split_stats': dict(split_stats)
    }

def update_config_file(target_dir='data_balanced'):
    """Update config.py to use new balanced dataset"""
    
    config_path = 'src/config.py'
    
    if not os.path.exists(config_path):
        print(f"⚠️  Config file not found: {config_path}")
        return
    
    # Read current config
    with open(config_path, 'r') as f:
        content = f.read()
    
    # Update DATA_DIR
    old_line = "DATA_DIR = 'data_preprocessed'"
    new_line = f"DATA_DIR = '{target_dir}'"
    
    if old_line in content:
        content = content.replace(old_line, new_line)
        
        # Write updated config
        with open(config_path, 'w') as f:
            f.write(content)
        
        print(f"✅ Updated config.py to use {target_dir}")
    else:
        print("⚠️  Could not find DATA_DIR in config.py, please update manually")

if __name__ == "__main__":
    # Create balanced split
    stats = create_balanced_split()
    
    # Update config file
    update_config_file()
    
    print("\n🚀 Next steps:")
    print("1. Verify the balanced dataset in 'data_balanced' folder")
    print("2. Update src/config.py if needed")
    print("3. Retrain your model: python src/train.py")
    print("4. Expect more stable and reliable validation metrics!")
