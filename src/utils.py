"""
Utility functions for dermatology classification
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import json
from datetime import datetime

import config

def set_seed(seed=42):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def plot_training_history(histories, save_path=None):
    """
    Plot training history across multiple phases with clean, visually appealing design
    
    Args:
        histories: List of tuples (phase_name, history_dict)
        save_path: Path to save plot
    """
    # Set style for better appearance
    plt.style.use('default')
    
    # Create figure with better spacing
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Dermatology Classification Training History', fontsize=20, fontweight='bold', y=0.98)
    
    # Define colors for each phase
    phase_colors = {
        'Phase 1': '#2E86AB',  # Blue
        'Phase 2': '#A23B72',  # Purple
        'Phase 3': '#F18F01'   # Orange
    }
    
    # Plot 1: Loss (Top Left)
    ax1 = plt.subplot(2, 2, 1)
    for phase_name, history in histories:
        epochs = range(1, len(history['loss']) + 1)
        color = phase_colors.get(phase_name, '#666666')
        
        # Plot with better styling
        ax1.plot(epochs, history['loss'], 
                label=f'{phase_name} Train', 
                color=color, 
                linewidth=2.5, 
                marker='o', 
                markersize=4,
                alpha=0.8)
        ax1.plot(epochs, history['val_loss'], 
                label=f'{phase_name} Val', 
                color=color, 
                linewidth=2.5, 
                marker='s', 
                markersize=4,
                linestyle='--',
                alpha=0.8)
    
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#f8f9fa')
    
    # Plot 2: Accuracy (Top Right)
    ax2 = plt.subplot(2, 2, 2)
    for phase_name, history in histories:
        epochs = range(1, len(history['accuracy']) + 1)
        color = phase_colors.get(phase_name, '#666666')
        
        ax2.plot(epochs, history['accuracy'], 
                label=f'{phase_name} Train', 
                color=color, 
                linewidth=2.5, 
                marker='o', 
                markersize=4,
                alpha=0.8)
        ax2.plot(epochs, history['val_accuracy'], 
                label=f'{phase_name} Val', 
                color=color, 
                linewidth=2.5, 
                marker='s', 
                markersize=4,
                linestyle='--',
                alpha=0.8)
    
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold', pad=20)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.legend(fontsize=10, framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor('#f8f9fa')
    ax2.set_ylim(0, 1)
    
    # Plot 3: Precision (Bottom Left)
    ax3 = plt.subplot(2, 2, 3)
    for phase_name, history in histories:
        if 'precision' in history and len(history['precision']) > 0:
            epochs = range(1, len(history['precision']) + 1)
            color = phase_colors.get(phase_name, '#666666')
            
            ax3.plot(epochs, history['precision'], 
                    label=f'{phase_name} Train', 
                    color=color, 
                    linewidth=2.5, 
                    marker='o', 
                    markersize=4,
                    alpha=0.8)
            ax3.plot(epochs, history['val_precision'], 
                    label=f'{phase_name} Val', 
                    color=color, 
                    linewidth=2.5, 
                    marker='s', 
                    markersize=4,
                    linestyle='--',
                    alpha=0.8)
    
    ax3.set_title('Training & Validation Precision', fontsize=14, fontweight='bold', pad=20)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Precision', fontsize=12)
    ax3.legend(fontsize=10, framealpha=0.9)
    ax3.grid(True, alpha=0.3)
    ax3.set_facecolor('#f8f9fa')
    ax3.set_ylim(0, 1)
    
    # Plot 4: Recall (Bottom Right)
    ax4 = plt.subplot(2, 2, 4)
    for phase_name, history in histories:
        if 'recall' in history and len(history['recall']) > 0:
            epochs = range(1, len(history['recall']) + 1)
            color = phase_colors.get(phase_name, '#666666')
            
            ax4.plot(epochs, history['recall'], 
                    label=f'{phase_name} Train', 
                    color=color, 
                    linewidth=2.5, 
                    marker='o', 
                    markersize=4,
                    alpha=0.8)
            ax4.plot(epochs, history['val_recall'], 
                    label=f'{phase_name} Val', 
                    color=color, 
                    linewidth=2.5, 
                    marker='s', 
                    markersize=4,
                    linestyle='--',
                    alpha=0.8)
    
    ax4.set_title('Training & Validation Recall', fontsize=14, fontweight='bold', pad=20)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Recall', fontsize=12)
    ax4.legend(fontsize=10, framealpha=0.9)
    ax4.grid(True, alpha=0.3)
    ax4.set_facecolor('#f8f9fa')
    ax4.set_ylim(0, 1)
    
    # Adjust layout with more spacing
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Add summary text box
    summary_text = "Training Summary:\n"
    for phase_name, history in histories:
        final_val_acc = history['val_accuracy'][-1] if history['val_accuracy'] else 0
        best_val_acc = max(history['val_accuracy']) if history['val_accuracy'] else 0
        summary_text += f"{phase_name}: Best Val Acc = {best_val_acc:.3f}, Final Val Acc = {final_val_acc:.3f}\n"
    
    # Add text box with summary
    fig.text(0.02, 0.02, summary_text, fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
             verticalalignment='bottom')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Training history plot saved to: {save_path}")
    
    plt.show()

def save_training_results(histories, model_name, results_dir):
    """
    Save training results to JSON
    
    Args:
        histories: List of tuples (phase_name, history_dict)
        model_name: Name of the model
        results_dir: Directory to save results
    """
    # Prepare results data
    results = {
        'model_name': model_name,
        'timestamp': datetime.now().isoformat(),
        'phases': {}
    }
    
    for phase_name, history in histories:
        results['phases'][phase_name] = {
            'epochs': len(history['loss']),
            'final_train_loss': history['loss'][-1],
            'final_val_loss': history['val_loss'][-1],
            'final_train_accuracy': history['accuracy'][-1],
            'final_val_accuracy': history['val_accuracy'][-1],
            'best_val_accuracy': max(history['val_accuracy']),
            'best_val_accuracy_epoch': history['val_accuracy'].index(max(history['val_accuracy'])) + 1
        }
        
        # Add other metrics if available
        for metric in ['precision', 'recall', 'top_3_accuracy']:
            if metric in history:
                results['phases'][phase_name][f'final_train_{metric}'] = history[metric][-1]
                results['phases'][phase_name][f'final_val_{metric}'] = history[f'val_{metric}'][-1]
    
    # Calculate overall statistics
    all_val_accuracies = []
    for _, history in histories:
        all_val_accuracies.extend(history['val_accuracy'])
    
    results['overall'] = {
        'total_epochs': sum(len(history['loss']) for _, history in histories),
        'best_val_accuracy': max(all_val_accuracies),
        'final_val_accuracy': all_val_accuracies[-1]
    }
    
    # Save to file
    save_path = os.path.join(results_dir, f'{model_name}_training_results.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Training results saved to: {save_path}")
    
    return results

def load_training_results(results_path):
    """Load training results from JSON file"""
    with open(results_path, 'r') as f:
        results = json.load(f)
    return results

def create_model_summary(model):
    """Create a summary of model architecture"""
    summary = {
        'total_params': model.count_params(),
        'trainable_params': sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]),
        'non_trainable_params': model.count_params() - sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]),
        'num_layers': len(model.layers),
        'input_shape': model.input_shape,
        'output_shape': model.output_shape
    }
    
    return summary

def print_model_summary(model):
    """Print model summary"""
    summary = create_model_summary(model)
    
    print("=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Total parameters: {summary['total_params']:,}")
    print(f"Trainable parameters: {summary['trainable_params']:,}")
    print(f"Non-trainable parameters: {summary['non_trainable_params']:,}")
    print(f"Number of layers: {summary['num_layers']}")
    print(f"Input shape: {summary['input_shape']}")
    print(f"Output shape: {summary['output_shape']}")
    print("=" * 60)

def get_class_distribution(data_dir):
    """Get class distribution from data directory"""
    class_counts = {}
    
    for class_name in config.CLASS_NAMES:
        class_dir = os.path.join(data_dir, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[class_name] = count
        else:
            class_counts[class_name] = 0
    
    return class_counts

def plot_class_distribution(data_dir, save_path=None):
    """Plot class distribution"""
    class_counts = get_class_distribution(data_dir)
    
    plt.figure(figsize=(12, 6))
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    
    bars = plt.bar(classes, counts)
    plt.title('Class Distribution')
    plt.xlabel('Class')
    plt.ylabel('Number of Images')
    plt.xticks(rotation=45)
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to: {save_path}")
    
    plt.show()

def calculate_class_weights(data_dir):
    """Calculate class weights for imbalanced data"""
    from sklearn.utils.class_weight import compute_class_weight
    
    class_counts = get_class_distribution(data_dir)
    classes = list(range(len(config.CLASS_NAMES)))
    counts = list(class_counts.values())
    
    # Create class labels array
    class_labels = []
    for i, count in enumerate(counts):
        class_labels.extend([i] * count)
    
    class_weights = compute_class_weight(
        'balanced',
        classes=classes,
        y=class_labels
    )
    
    class_weight_dict = dict(enumerate(class_weights))
    return class_weight_dict

def save_config(config_dict, save_path):
    """Save configuration to JSON file"""
    with open(save_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    print(f"Configuration saved to: {save_path}")

def load_config(config_path):
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    return config_dict

def create_directory_structure():
    """Create necessary directories"""
    directories = [
        config.MODEL_SAVE_DIR,
        config.CHECKPOINT_DIR,
        config.RESULTS_DIR
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def get_gpu_info():
    """Get GPU information if available"""
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        print(f"Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
        
        # Enable memory growth
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("Memory growth enabled for all GPUs")
        except RuntimeError as e:
            print(f"Error setting memory growth: {e}")
    else:
        print("No GPUs found, using CPU")

def setup_mixed_precision():
    """Setup mixed precision training"""
    if config.USE_MIXED_PRECISION:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print("Mixed precision training enabled")
    else:
        print("Mixed precision training disabled")
