"""
Training script for dermatology classification using MobileNet
"""

import os
import numpy as np
import tensorflow as tf
from datetime import datetime
import json
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, 
    LearningRateScheduler, CSVLogger, Callback
)

import config
from model import create_mobilenet_model, compile_model, unfreeze_layers, get_model_summary
from utils import plot_training_history, save_training_results, set_seed

class CleanMetricsCallback(Callback):
    """Custom callback for clean metrics display with step progress"""
    
    def __init__(self, phase_name):
        super().__init__()
        self.phase_name = phase_name
        self.epoch_metrics = {}
        self.current_step = 0
        self.total_steps = 0
        
    def on_epoch_begin(self, epoch, logs=None):
        print(f"\n{self.phase_name} - Epoch {epoch + 1}/{self.params['epochs']}")
        print("-" * 60)
        self.current_step = 0
        
    def on_batch_begin(self, batch, logs=None):
        self.current_step += 1
        if self.total_steps == 0:
            self.total_steps = self.params['steps']
        
        # Show step progress on same line, updating the number
        print(f"Step {self.current_step}/{self.total_steps}", end='\r')
        
    def on_epoch_end(self, epoch, logs=None):
        # Clear the step progress line
        print(" " * 50, end='\r')
        
        # Extract metrics
        train_acc = logs.get('accuracy', 0)
        val_acc = logs.get('val_accuracy', 0)
        train_loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        
        # Get additional metrics if available
        train_precision = logs.get('precision', 0)
        val_precision = logs.get('val_precision', 0)
        train_recall = logs.get('recall', 0)
        val_recall = logs.get('val_recall', 0)
        
        # Display metrics in a clean format
        print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if train_precision > 0:
            print(f"Train Prec: {train_precision:.4f} | Val Prec: {val_precision:.4f}")
            print(f"Train Rec: {train_recall:.4f} | Val Rec: {val_recall:.4f}")
        
        # Show improvement
        if epoch > 0:
            acc_improvement = val_acc - self.epoch_metrics.get('val_accuracy', val_acc)
            if acc_improvement > 0:
                print(f"✓ Val Acc improved by {acc_improvement:.4f}")
            elif acc_improvement < 0:
                print(f"⚠ Val Acc decreased by {abs(acc_improvement):.4f}")
        
        # Store metrics for next epoch
        self.epoch_metrics = logs.copy()
        print("=" * 60)

class DermatologyTrainer:
    def __init__(self):
        """Initialize trainer with configuration"""
        self.config = config
        self.class_names = config.CLASS_NAMES
        self.num_classes = config.NUM_CLASSES
        
        # Create directories
        os.makedirs(self.config.MODEL_SAVE_DIR, exist_ok=True)
        os.makedirs(self.config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.config.RESULTS_DIR, exist_ok=True)
        
        # Set random seed
        set_seed(self.config.RANDOM_SEED)
        
    def create_data_generators(self):
        """Create data generators for training, validation, and test"""
        
        # Training data generator with minimal augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=self.config.ROTATION_RANGE,
            width_shift_range=self.config.WIDTH_SHIFT_RANGE,
            height_shift_range=self.config.HEIGHT_SHIFT_RANGE,
            horizontal_flip=self.config.HORIZONTAL_FLIP,
            brightness_range=self.config.BRIGHTNESS_RANGE,
            fill_mode='nearest'
        )
        
        # Validation and test data generator (no augmentation)
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            self.config.TRAIN_DIR,
            target_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=True
        )
        
        val_generator = val_test_datagen.flow_from_directory(
            self.config.VAL_DIR,
            target_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            self.config.TEST_DIR,
            target_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {val_generator.samples}")
        print(f"Test samples: {test_generator.samples}")
        print(f"Classes: {train_generator.class_indices}")
        
        return train_generator, val_generator, test_generator
    
    def get_class_weights(self, train_generator):
        """Calculate class weights for imbalanced data"""
        from sklearn.utils.class_weight import compute_class_weight
        
        # Get class labels
        class_labels = train_generator.classes
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(class_labels),
            y=class_labels
        )
        
        # Create class weight dictionary
        class_weight_dict = dict(enumerate(class_weights))
        print(f"Class weights: {class_weight_dict}")
        
        return class_weight_dict
    
    def create_callbacks(self, model_name, phase):
        """Create training callbacks"""
        
        callbacks = [
            # Clean metrics display
            CleanMetricsCallback(f"Phase {phase}"),
            
            # Early stopping
            EarlyStopping(
                monitor='val_accuracy',
                patience=self.config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=0  # Set to 0 to avoid duplicate output
            ),
            
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=self.config.REDUCE_LR_FACTOR,
                patience=self.config.REDUCE_LR_PATIENCE,
                min_lr=self.config.MIN_LR,
                verbose=0  # Set to 0 to avoid duplicate output
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                filepath=os.path.join(self.config.CHECKPOINT_DIR, f'{model_name}_phase{phase}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=0  # Set to 0 to avoid duplicate output
            ),
            
            # CSV logger
            CSVLogger(
                filename=os.path.join(self.config.RESULTS_DIR, f'{model_name}_phase{phase}_training.csv'),
                append=True
            )
        ]
        
        # Add learning rate scheduler for phase 3
        if phase == 3 and self.config.LR_SCHEDULE == 'cosine':
            callbacks.append(
                LearningRateScheduler(self.cosine_annealing_schedule, verbose=0)
            )
        
        return callbacks
    
    def cosine_annealing_schedule(self, epoch, lr):
        """Cosine annealing learning rate schedule"""
        epochs = self.config.PHASE3_EPOCHS
        return lr * (1 + np.cos(np.pi * epoch / epochs)) / 2
    
    def train_phase1(self, model, base_model, train_gen, val_gen, model_name):
        """Phase 1: Train only the custom head with frozen backbone"""
        print("\n" + "="*60)
        print("PHASE 1: TRAINING CUSTOM HEAD (FROZEN BACKBONE)")
        print("="*60)
        
        # Keep base model frozen
        base_model.trainable = False
        
        # Compile model
        model = compile_model(model, learning_rate=self.config.LEARNING_RATE)
        
        # Get class weights
        class_weights = self.get_class_weights(train_gen)
        
        # Create callbacks
        callbacks = self.create_callbacks(model_name, 1)
        
        # Train model
        history = model.fit(
            train_gen,
            epochs=self.config.PHASE1_EPOCHS,
            validation_data=val_gen,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=0  # Use custom callback for clean output
        )
        
        return model, history
    
    def train_phase2(self, model, base_model, train_gen, val_gen, model_name):
        """Phase 2: Fine-tune last layers of backbone"""
        print("\n" + "="*60)
        print("PHASE 2: FINE-TUNING LAST LAYERS")
        print("="*60)
        
        # Unfreeze last layers
        base_model = unfreeze_layers(base_model, num_layers_to_unfreeze=20)
        
        # Lower learning rate
        lr = self.config.LEARNING_RATE * 0.1
        model = compile_model(model, learning_rate=lr)
        
        # Get class weights
        class_weights = self.get_class_weights(train_gen)
        
        # Create callbacks
        callbacks = self.create_callbacks(model_name, 2)
        
        # Train model
        history = model.fit(
            train_gen,
            epochs=self.config.PHASE2_EPOCHS,
            validation_data=val_gen,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=0  # Use custom callback for clean output
        )
        
        return model, history
    
    def train_phase3(self, model, base_model, train_gen, val_gen, model_name):
        """Phase 3: Full fine-tuning with very low learning rate"""
        print("\n" + "="*60)
        print("PHASE 3: FULL FINE-TUNING")
        print("="*60)
        
        # Unfreeze all layers
        base_model.trainable = True
        
        # Very low learning rate
        lr = self.config.LEARNING_RATE * 0.01
        model = compile_model(model, learning_rate=lr)
        
        # Get class weights
        class_weights = self.get_class_weights(train_gen)
        
        # Create callbacks
        callbacks = self.create_callbacks(model_name, 3)
        
        # Train model
        history = model.fit(
            train_gen,
            epochs=self.config.PHASE3_EPOCHS,
            validation_data=val_gen,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=0  # Use custom callback for clean output
        )
        
        return model, history
    
    def train_model(self, model_name="dermatology_mobilenet"):
        """Complete training pipeline"""
        print("STARTING DERMATOLOGY CLASSIFICATION TRAINING")
        print("="*60)
        
        # Create data generators
        train_gen, val_gen, test_gen = self.create_data_generators()
        
        # Create model
        model, base_model = create_mobilenet_model(
            input_shape=(*self.config.IMAGE_SIZE, 3),
            num_classes=self.config.NUM_CLASSES,
            dropout_rate=self.config.DROPOUT_RATE,
            l2_reg=self.config.WEIGHT_DECAY
        )
        
        # Print model summary
        get_model_summary(model)
        
        # Training phases
        all_histories = []
        
        # Phase 1: Train head
        model, history1 = self.train_phase1(model, base_model, train_gen, val_gen, model_name)
        all_histories.append(('Phase 1', history1.history))
        
        # Phase 2: Fine-tune last layers
        model, history2 = self.train_phase2(model, base_model, train_gen, val_gen, model_name)
        all_histories.append(('Phase 2', history2.history))
        
        # Phase 3: Full fine-tuning
        model, history3 = self.train_phase3(model, base_model, train_gen, val_gen, model_name)
        all_histories.append(('Phase 3', history3.history))
        
        # Save final model
        model_path = os.path.join(self.config.MODEL_SAVE_DIR, f'{model_name}_final.h5')
        model.save(model_path)
        print(f"\nModel saved to: {model_path}")
        
        # Plot training history
        plot_training_history(all_histories, save_path=os.path.join(self.config.RESULTS_DIR, f'{model_name}_training_history.png'))
        
        # Save training results
        save_training_results(all_histories, model_name, self.config.RESULTS_DIR)
        
        return model, all_histories, test_gen

if __name__ == "__main__":
    # Create trainer
    trainer = DermatologyTrainer()
    
    # Train model
    model, histories, test_gen = trainer.train_model()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
