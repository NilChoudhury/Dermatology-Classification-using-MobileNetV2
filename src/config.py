"""
Global configuration settings for dermatology classification
"""

import os

# Dataset paths
DATA_DIR = 'data_balanced'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# Model settings
MODEL_NAME = 'mobilenetv2'
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 8
CLASS_NAMES = ['Acne', 'Bullous', 'Candidiasis', 'Infestations_Bites', 
               'Lupus', 'Psoriasis', 'Rosacea', 'Tinea']

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.2

# Optimizer settings
OPTIMIZER = 'adam'
BETA_1 = 0.9
BETA_2 = 0.999
EPSILON = 1e-7

# Learning rate schedule
LR_SCHEDULE = 'cosine'  # 'cosine', 'step', 'exponential'
WARMUP_EPOCHS = 5
MIN_LR = 1e-7

# Callbacks
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5

# Model paths
MODEL_SAVE_DIR = 'saved_models'
CHECKPOINT_DIR = 'checkpoints'
RESULTS_DIR = 'results'

# Training phases
PHASE1_EPOCHS = 20  # Train head only
PHASE2_EPOCHS = 15  # Fine-tune last layers
PHASE3_EPOCHS = 15  # Full fine-tuning

# Data augmentation (minimal since data is preprocessed)
ROTATION_RANGE = 10
WIDTH_SHIFT_RANGE = 0.1
HEIGHT_SHIFT_RANGE = 0.1
HORIZONTAL_FLIP = True
BRIGHTNESS_RANGE = [0.9, 1.1]

# Evaluation
TOP_K_ACCURACY = 3
CONFIDENCE_THRESHOLD = 0.5

# Reproducibility
RANDOM_SEED = 42

# Device settings
USE_MIXED_PRECISION = True
NUM_WORKERS = 4
