"""
Model evaluation script for dermatology classification
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import label_binarize

import config
from utils import set_seed

class ModelEvaluator:
    def __init__(self, model_path, class_names=None):
        """
        Initialize model evaluator
        
        Args:
            model_path: Path to saved model
            class_names: List of class names
        """
        self.model_path = model_path
        self.class_names = class_names or config.CLASS_NAMES
        self.num_classes = len(self.class_names)
        
        # Load model
        self.model = tf.keras.models.load_model(model_path)
        print(f"Model loaded from: {model_path}")
        
        # Set random seed
        set_seed(config.RANDOM_SEED)
    
    def create_test_generator(self):
        """Create test data generator"""
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        test_generator = test_datagen.flow_from_directory(
            config.TEST_DIR,
            target_size=config.IMAGE_SIZE,
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"Test samples: {test_generator.samples}")
        print(f"Test classes: {test_generator.class_indices}")
        
        return test_generator
    
    def evaluate_model(self, test_generator):
        """
        Evaluate model on test set
        
        Args:
            test_generator: Test data generator
            
        Returns:
            dict: Evaluation metrics
        """
        print("\n" + "="*60)
        print("EVALUATING MODEL")
        print("="*60)
        
        # Get predictions
        print("Generating predictions...")
        y_pred_proba = self.model.predict(test_generator, verbose=1)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Get true labels
        y_true = test_generator.classes
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        # Top-3 accuracy
        top3_accuracy = tf.keras.metrics.top_k_categorical_accuracy(
            tf.keras.utils.to_categorical(y_true, self.num_classes),
            y_pred_proba,
            k=3
        ).numpy()
        
        print(f"\nEVALUATION RESULTS:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Top-3 Accuracy: {top3_accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Classification report
        print(f"\nCLASSIFICATION REPORT:")
        print(classification_report(y_true, y_pred, target_names=self.class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        self.plot_confusion_matrix(cm, save_path=os.path.join(config.RESULTS_DIR, 'confusion_matrix.png'))
        
        # ROC AUC (if binary classification, otherwise use macro average)
        try:
            if self.num_classes == 2:
                roc_auc = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:
                # Multi-class ROC AUC
                y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
                roc_auc = roc_auc_score(y_true_bin, y_pred_proba, average='macro', multi_class='ovr')
            print(f"ROC AUC: {roc_auc:.4f}")
        except:
            roc_auc = None
            print("ROC AUC: Could not be calculated")
        
        # Per-class accuracy
        per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
        print(f"\nPER-CLASS ACCURACY:")
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name}: {per_class_accuracy[i]:.4f}")
        
        # Store results
        results = {
            'accuracy': float(accuracy),
            'top3_accuracy': float(top3_accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc) if roc_auc is not None else None,
            'per_class_accuracy': per_class_accuracy.tolist(),
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        }
        
        return results
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def plot_prediction_samples(self, test_generator, num_samples=16, save_path=None):
        """Plot sample predictions"""
        import matplotlib.pyplot as plt
        
        # Get a batch of test data
        batch_x, batch_y = next(iter(test_generator))
        
        # Get predictions
        predictions = self.model.predict(batch_x, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(batch_y, axis=1)
        
        # Create subplot
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        axes = axes.ravel()
        
        for i in range(min(num_samples, len(batch_x))):
            # Plot image
            axes[i].imshow(batch_x[i])
            
            # Get prediction info
            true_class = self.class_names[true_classes[i]]
            pred_class = self.class_names[predicted_classes[i]]
            confidence = predictions[i][predicted_classes[i]]
            
            # Color based on correctness
            color = 'green' if true_classes[i] == predicted_classes[i] else 'red'
            
            # Set title
            axes[i].set_title(f'True: {true_class}\nPred: {pred_class}\nConf: {confidence:.3f}',
                            color=color, fontsize=10)
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Sample predictions saved to: {save_path}")
        
        plt.show()
    
    def save_results(self, results, save_path=None):
        """Save evaluation results to JSON"""
        import json
        
        if save_path is None:
            save_path = os.path.join(config.RESULTS_DIR, 'evaluation_results.json')
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Evaluation results saved to: {save_path}")

def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate dermatology classification model')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to saved model')
    parser.add_argument('--plot_samples', action='store_true',
                       help='Plot sample predictions')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = ModelEvaluator(args.model_path)
    
    # Create test generator
    test_generator = evaluator.create_test_generator()
    
    # Evaluate model
    results = evaluator.evaluate_model(test_generator)
    
    # Plot sample predictions if requested
    if args.plot_samples:
        evaluator.plot_prediction_samples(test_generator, 
                                        save_path=os.path.join(config.RESULTS_DIR, 'sample_predictions.png'))
    
    # Save results
    evaluator.save_results(results)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED!")
    print("="*60)

if __name__ == "__main__":
    main()
