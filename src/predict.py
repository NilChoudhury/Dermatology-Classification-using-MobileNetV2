"""
Prediction script for dermatology classification
"""

import os
import numpy as np
import tensorflow as tf
from PIL import Image
import argparse
import json

import config
from utils import set_seed

class DermatologyPredictor:
    def __init__(self, model_path, class_names=None):
        """
        Initialize predictor
        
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
    
    def preprocess_image(self, image_path):
        """
        Preprocess single image for prediction
        
        Args:
            image_path: Path to image file
            
        Returns:
            np.array: Preprocessed image
        """
        # Load image
        image = Image.open(image_path)
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize image
        image = image.resize(config.IMAGE_SIZE)
        
        # Convert to array and normalize
        image_array = np.array(image) / 255.0
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    def predict_single(self, image_path, return_probabilities=False):
        """
        Predict single image
        
        Args:
            image_path: Path to image file
            return_probabilities: Whether to return class probabilities
            
        Returns:
            dict: Prediction results
        """
        # Preprocess image
        image_array = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(image_array, verbose=0)
        
        # Get predicted class
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = self.class_names[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx]
        
        # Get top-3 predictions
        top3_indices = np.argsort(predictions[0])[-3:][::-1]
        top3_predictions = [
            {
                'class': self.class_names[idx],
                'confidence': float(predictions[0][idx])
            }
            for idx in top3_indices
        ]
        
        result = {
            'image_path': image_path,
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'top3_predictions': top3_predictions
        }
        
        if return_probabilities:
            result['all_probabilities'] = {
                self.class_names[i]: float(predictions[0][i])
                for i in range(self.num_classes)
            }
        
        return result
    
    def predict_batch(self, image_paths, return_probabilities=False):
        """
        Predict multiple images
        
        Args:
            image_paths: List of image paths
            return_probabilities: Whether to return class probabilities
            
        Returns:
            list: List of prediction results
        """
        results = []
        
        print(f"Predicting {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths):
            try:
                result = self.predict_single(image_path, return_probabilities)
                results.append(result)
                print(f"Processed {i+1}/{len(image_paths)}: {os.path.basename(image_path)} -> {result['predicted_class']} ({result['confidence']:.3f})")
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def predict_directory(self, directory_path, return_probabilities=False):
        """
        Predict all images in a directory
        
        Args:
            directory_path: Path to directory containing images
            return_probabilities: Whether to return class probabilities
            
        Returns:
            list: List of prediction results
        """
        # Get all image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        image_paths = []
        
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                if file.lower().endswith(image_extensions):
                    image_paths.append(os.path.join(root, file))
        
        print(f"Found {len(image_paths)} images in {directory_path}")
        
        return self.predict_batch(image_paths, return_probabilities)
    
    def save_predictions(self, predictions, save_path):
        """
        Save predictions to JSON file
        
        Args:
            predictions: List of prediction results
            save_path: Path to save JSON file
        """
        with open(save_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        print(f"Predictions saved to: {save_path}")
    
    def print_summary(self, predictions):
        """Print prediction summary"""
        if not predictions:
            print("No predictions to summarize")
            return
        
        # Count predictions by class
        class_counts = {}
        total_confidence = 0
        valid_predictions = 0
        
        for pred in predictions:
            if 'error' not in pred:
                class_name = pred['predicted_class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                total_confidence += pred['confidence']
                valid_predictions += 1
        
        print(f"\nPREDICTION SUMMARY:")
        print(f"Total images processed: {len(predictions)}")
        print(f"Valid predictions: {valid_predictions}")
        print(f"Average confidence: {total_confidence/valid_predictions:.3f}")
        
        print(f"\nPredictions by class:")
        for class_name, count in sorted(class_counts.items()):
            percentage = (count / valid_predictions) * 100
            print(f"  {class_name}: {count} ({percentage:.1f}%)")

def main():
    """Main prediction function"""
    parser = argparse.ArgumentParser(description='Predict dermatology conditions from images')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to saved model')
    parser.add_argument('--image_path', type=str,
                       help='Path to single image')
    parser.add_argument('--directory', type=str,
                       help='Path to directory containing images')
    parser.add_argument('--output', type=str,
                       help='Path to save predictions JSON file')
    parser.add_argument('--probabilities', action='store_true',
                       help='Include all class probabilities in output')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = DermatologyPredictor(args.model_path)
    
    # Make predictions
    if args.image_path:
        # Single image prediction
        result = predictor.predict_single(args.image_path, args.probabilities)
        print(f"\nPREDICTION RESULT:")
        print(f"Image: {result['image_path']}")
        print(f"Predicted class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Top-3 predictions:")
        for i, pred in enumerate(result['top3_predictions'], 1):
            print(f"  {i}. {pred['class']}: {pred['confidence']:.3f}")
        
        predictions = [result]
        
    elif args.directory:
        # Directory prediction
        predictions = predictor.predict_directory(args.directory, args.probabilities)
        predictor.print_summary(predictions)
        
    else:
        print("Please provide either --image_path or --directory")
        return
    
    # Save predictions if output path provided
    if args.output:
        predictor.save_predictions(predictions, args.output)

if __name__ == "__main__":
    main()
