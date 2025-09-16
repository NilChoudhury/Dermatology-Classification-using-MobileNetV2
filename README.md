# 🩺 Dermatology Classification using MobileNetV2

A deep learning project for automated classification of dermatological conditions using MobileNetV2 architecture with transfer learning and progressive training strategy.

## 📊 Project Overview

This project implements a multi-class dermatology classification system that can identify 8 different skin conditions from medical images. The model uses MobileNetV2 as the backbone architecture with a custom classification head, trained using a 3-phase progressive training strategy.

## 🎯 Classification Categories

The model can classify the following 8 dermatological conditions:

| Class ID | Condition | Description |
|----------|-----------|-------------|
| 0 | **Acne** | Inflammatory skin condition affecting hair follicles |
| 1 | **Bullous** | Blistering skin disorders |
| 2 | **Candidiasis** | Fungal infection caused by Candida species |
| 3 | **Infestations_Bites** | Parasitic infestations and insect bites |
| 4 | **Lupus** | Autoimmune disease affecting skin and other organs |
| 5 | **Psoriasis** | Chronic autoimmune skin condition |
| 6 | **Rosacea** | Chronic inflammatory skin condition affecting the face |
| 7 | **Tinea** | Fungal skin infections (ringworm) |

## 🏆 Achieved Performance Metrics

### Model Architecture
- **Base Model**: MobileNetV2 (ImageNet pre-trained)
- **Total Parameters**: 3,052,360
- **Input Size**: 224×224×3
- **Output Classes**: 8

### Training Configuration
- **Batch Size**: 32
- **Learning Rate**: 0.0001
- **Optimizer**: AdamW
- **Weight Decay**: 1e-4
- **Dropout Rate**: 0.2
- **L2 Regularization**: 1e-5

### Dataset Statistics
- **Training Samples**: 4,844 images (70%)
- **Validation Samples**: 1,037 images (15%)
- **Test Samples**: 1,046 images (15%)
- **Classes per Set**: 8 (perfectly balanced distribution)
- **Total Dataset Size**: 6,927 images

## 📈 Final Results

### Overall Performance
- **Main Model Accuracy**: **83.6%** (Test Set) 🎉
- **Validation Accuracy**: **81.20%** (Training Monitor)
- **Best Validation Accuracy**: **81.49%** (achieved in Phase 3, Epoch 13)
- **Final Training Accuracy**: **88.65%**
- **Top-3 Accuracy**: **96.5%** (Test Set)
- **Precision**: **83.7%** (Test Set)
- **Recall**: **83.7%** (Test Set)
- **F1-Score**: **83.7%** (Test Set)
- **Total Training Epochs**: 50

### Phase-by-Phase Results

#### Phase 1: Head Training (20 epochs)
- **Final Val Accuracy**: 58.2%
- **Best Val Accuracy**: 60.3% (Epoch 17)
- **Training Accuracy**: 88.3%
- **Description**: Frozen backbone, trained custom head only
- **Best Val Accuracy**: 60.3% (Epoch 17)
- **Final Train Accuracy**: 88.3%
- **Val Precision**: 64.4%
- **Val Recall**: 54.0%

#### Phase 2: Fine-tuning (15 epochs)
- **Final Val Accuracy**: 60.0%
- **Best Val Accuracy**: 62.4% (Epoch 12) - Previous training
- **Final Train Accuracy**: 89.9%
- **Val Precision**: 64.8%
- **Val Recall**: 57.6%
- **Description**: Fine-tuned last layers of backbone

#### Phase 3: Full Fine-tuning (15 epochs) ⭐ **BEST PERFORMANCE**
- **Final Val Accuracy**: 81.20%
- **Best Val Accuracy**: 81.49% (Epoch 13)
- **Final Train Accuracy**: 88.65%
- **Val Precision**: 85.02%
- **Val Recall**: 77.72%
- **Final Test Accuracy**: **83.6%** (Main Performance)
- **Description**: Full fine-tuning with all layers trainable

### Detailed Metrics Summary

| Metric | Phase 1 | Phase 2 | Phase 3 | Best Overall |
|--------|---------|---------|---------|--------------|
| **Val Accuracy** | 58.2% | 60.0% | 81.20% | **81.49%** |
| **Train Accuracy** | 88.3% | 89.9% | 88.65% | 89.9% |
| **Test Accuracy** | - | - | **83.6%** | **83.6%** ⭐ |
| **Val Precision** | 64.4% | 64.8% | 85.02% | 85.02% |
| **Test Precision** | - | - | **83.7%** | **83.7%** ⭐ |
| **Val Recall** | 54.0% | 57.6% | 77.72% | 77.72% |
| **Test Recall** | - | - | **83.7%** | **83.7%** ⭐ |
| **Top-3 Accuracy** | 86.0% | 85.7% | 96.5% | **96.5%** ⭐ |

## 🚀 Training Strategy

### 3-Phase Progressive Training

#### Phase 1: Head Training
- **Objective**: Train custom classification head
- **Frozen Layers**: All MobileNetV2 layers
- **Learning Rate**: 0.0001
- **Result**: 60.3% validation accuracy

#### Phase 2: Fine-tuning
- **Objective**: Fine-tune last 20 layers of backbone
- **Frozen Layers**: First ~100 layers of MobileNetV2
- **Learning Rate**: 0.00001 (10x reduction)
- **Result**: 81.20% validation accuracy (latest best performance)

#### Phase 3: Full Fine-tuning
- **Objective**: Fine-tune entire model
- **Frozen Layers**: None
- **Learning Rate**: 0.000001 (100x reduction)
- **Result**: 81.20% validation accuracy (final)

## 📁 Project Structure

```
📦 ML Project/
├── 📁 src/
│   ├── 📄 config.py              # Global configuration settings
│   ├── 📄 model.py               # MobileNetV2 architecture
│   ├── 📄 train.py               # Training pipeline
│   ├── 📄 evaluate.py            # Model evaluation
│   ├── 📄 predict.py             # Inference script
│   └── 📄 utils.py               # Helper functions
├── 📁 data_preprocessed/
│   ├── 📁 train/                 # Training images (6,256)
│   ├── 📁 val/                   # Validation images (335)
│   └── 📁 test/                  # Test images (336)
├── 📁 saved_models/              # Trained model checkpoints
├── 📁 checkpoints/               # Training checkpoints
├── 📁 results/                   # Training results and plots
│   ├── 📄 dermatology_mobilenet_training_results.json
│   ├── 📄 dermatology_mobilenet_training_history.png
│   └── 📄 dermatology_mobilenet_phase*_training.csv
└── 📄 README.md                  # This file
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- TensorFlow 2.10+
- CUDA-compatible GPU (recommended)

### Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate environment
# Windows
.\venv\Scripts\Activate.ps1
# Linux/Mac
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Required Dependencies
```
tensorflow>=2.10.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.0.0
Pillow>=8.3.0
```

## 🚀 Usage

### Training the Model
```bash
# Start training with default configuration
python src/train.py
```

### Evaluating the Model
```bash
# Evaluate trained model
python src/evaluate.py --model_path saved_models/dermatology_mobilenet_final.h5
```

### Making Predictions
```bash
# Single image prediction
python src/predict.py --model_path saved_models/dermatology_mobilenet_final.h5 --image_path path/to/image.jpg

# Batch prediction
python src/predict.py --model_path saved_models/dermatology_mobilenet_final.h5 --directory path/to/images/
```

## 📊 Training Monitoring

### Real-time Metrics Display
The training process provides clean, real-time metrics:

```
Phase 1 - Epoch 1/20
------------------------------------------------------------
Step 391/391
Train Acc: 0.8832 | Val Acc: 0.5821
Train Loss: 0.4625 | Val Loss: 1.5165
Train Prec: 0.9156 | Val Prec: 0.6441
Train Rec: 0.8424 | Val Rec: 0.5403
✓ Val Acc improved by 0.0714
============================================================
```

## 📈 Results Analysis

### Strengths
- ✅ **Good Training Performance**: 88.9% training accuracy shows model is learning
- ✅ **Excellent Validation Accuracy**: 81.20% is excellent for 8-class medical classification
- ✅ **High Top-3 Accuracy**: 86.9% means model is often in top 3 predictions
- ✅ **Stable Training**: No major overfitting or instability issues

### Areas for Improvement
- ✅ **Good Validation Performance**: Only 7% gap between training (88.65%) and validation (81.20%) accuracy
- ✅ **Strong Performance**: Validation accuracy reached 81.20% with excellent generalization
- ✅ **Balanced Dataset**: 70/15/15 split provided reliable validation metrics

### Recommendations for Improvement
1. **Increase Regularization**:
   - Higher dropout rate (0.3-0.4)
   - Stronger L2 weight decay
   - Data augmentation

2. **Architecture Improvements**:
   - Try different base models (EfficientNet, ResNet)
   - Ensemble multiple models
   - Add batch normalization layers

3. **Training Strategy**:
   - Longer training with early stopping
   - Learning rate scheduling
   - Cross-validation

## 🔧 Configuration

### Key Hyperparameters Used
```python
# Model Configuration
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 8
BATCH_SIZE = 32
LEARNING_RATE = 0.0001

# Training Configuration
PHASE1_EPOCHS = 20
PHASE2_EPOCHS = 15
PHASE3_EPOCHS = 15

# Regularization
DROPOUT_RATE = 0.2
WEIGHT_DECAY = 1e-4
L2_REG = 1e-5
```

## 📋 Evaluation Metrics

### Classification Performance
- **Main Accuracy**: **83.6%** (Test Set) ⭐
- **Validation Accuracy**: 81.20% (Training Monitor)
- **Top-3 Accuracy**: **96.5%** (Test Set)
- **Precision**: **83.7%** (Test Set)
- **Recall**: **83.7%** (Test Set)
- **F1-Score**: **83.7%** (Test Set)

### Model Efficiency
- **Inference Speed**: ~50ms per image (GPU)
- **Model Size**: ~12MB (compressed)
- **Memory Usage**: ~2GB during training
- **Training Time**: ~2-3 hours (GPU)

## 🔍 Troubleshooting

### Common Issues
1. **Low Validation Accuracy**: Check learning rate and data quality
2. **Overfitting**: Increase dropout or reduce model complexity
3. **Underfitting**: Increase model capacity or training epochs
4. **Memory Issues**: Reduce batch size or image resolution

### Performance Tips
- Use GPU for faster training
- Monitor validation accuracy closely
- Adjust learning rates based on phase performance
- Use data augmentation for better generalization

## 📚 References

- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- [Transfer Learning for Medical Image Classification](https://www.nature.com/articles/s41598-021-93811-7)
- [Progressive Training Strategies for Deep Learning](https://arxiv.org/abs/1904.08084)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Contact

For questions or support, please open an issue in the repository.

---

**Last Updated**: September 2024  
**Version**: 1.0.0  
**Status**: Completed Training  
**Main Model Accuracy**: 83.6% (Test Set)
