# 🚀 Dermatology Classification Project - Collaborator Roadmap

## 📋 Project Overview
**Project Name:** Dermatology Classification using MobileNetV2  
**Model Type:** Deep Learning Image Classification  
**Classes:** 8 dermatological conditions  
**Final Accuracy:** 83.6% test accuracy  
**Architecture:** MobileNetV2 with progressive training strategy  

## 🎯 What This Project Does
This project classifies 8 common dermatological conditions:
1. **Tinea** (Ringworm) - Very common in India
2. **Candidiasis** - Very common in India  
3. **Acne** - Very common in India
4. **Psoriasis** - Moderately common in India
5. **Rosacea** - Less common in India
6. **Lupus** - Rare
7. **Bullous** - Rare
8. **Infestations_Bites** - Moderate prevalence

## 🛠️ Prerequisites

### System Requirements
- **OS:** Windows 10/11, macOS, or Linux
- **Python:** 3.8 or higher
- **RAM:** Minimum 8GB (16GB recommended)
- **Storage:** At least 5GB free space
- **GPU:** Optional but recommended for faster training

### Required Software
- Python 3.8+
- Git (for version control)
- Jupyter Notebook (optional, for analysis)

## 📦 Package Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/NilChoudhury/Dermatology-Classification-using-MobileNetV2.git
cd Dermatology-Classification-using-MobileNetV2
```

### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python -m venv dermatology_env

# Activate virtual environment
# Windows:
dermatology_env\Scripts\activate
# macOS/Linux:
source dermatology_env/bin/activate
```

### Step 3: Install Required Packages
```bash
pip install --upgrade pip
pip install tensorflow==2.13.0
pip install numpy==1.24.3
pip install pandas==2.0.3
pip install matplotlib==3.7.2
pip install seaborn==0.12.2
pip install scikit-learn==1.3.0
pip install opencv-python==4.8.0.76
pip install pillow==10.0.0
pip install optuna==3.3.0
pip install tqdm==4.65.0
```

### Step 4: Verify Installation
```bash
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
python -c "import numpy as np; print('NumPy version:', np.__version__)"
```

## 📁 Project Structure
```
Dermatology-Classification-using-MobileNetV2/
├── src/                          # Source code
│   ├── config.py                 # Configuration settings
│   ├── model.py                  # Model architecture
│   ├── train.py                  # Training pipeline
│   ├── evaluate.py               # Model evaluation
│   ├── predict.py                # Prediction functions
│   └── utils.py                  # Utility functions
├── data_balanced/                # Balanced dataset (70/15/15 split)
│   ├── train/                    # Training images
│   ├── val/                      # Validation images
│   └── test/                     # Test images
├── results/                      # Training results and metrics
│   ├── models/                   # Trained model files
│   ├── training_results/         # Training plots and CSVs
│   └── model_evaluation/         # Evaluation plots
├── split_dataset.py              # Dataset splitting script
├── COLLABORATOR_ROADMAP.md       # This file
└── README.md                     # Project documentation
```

## 🚀 Quick Start Guide

### Option 1: Use Pre-trained Model (Recommended for Testing)
```bash
# Test the pre-trained model
python src/predict.py --image_path "path/to/test/image.jpg"
```

### Option 2: Train from Scratch
```bash
# Start training (this will take several hours)
python src/train.py
```

## 📊 Training Process

### Phase 1: Frozen Backbone (Epochs 1-10)
- **Purpose:** Train only the classification head
- **Learning Rate:** 0.0001
- **Expected Time:** 30-45 minutes
- **Expected Accuracy:** 60-70%

### Phase 2: Fine-tune Last Layers (Epochs 11-20)
- **Purpose:** Unfreeze and train last few layers
- **Learning Rate:** 0.00005
- **Expected Time:** 30-45 minutes
- **Expected Accuracy:** 70-80%

### Phase 3: Full Fine-tuning (Epochs 21-30)
- **Purpose:** Train entire model
- **Learning Rate:** 0.00001
- **Expected Time:** 30-45 minutes
- **Expected Accuracy:** 80-85%

## 🔧 Configuration Options

### Modify Training Parameters
Edit `src/config.py` to change:
- Batch size
- Image size
- Number of epochs per phase
- Learning rates
- Data augmentation settings

### Modify Model Architecture
Edit `src/model.py` to change:
- Model architecture (MobileNetV2, ResNet, etc.)
- Number of classes
- Dropout rates
- Dense layer sizes

## 📈 Monitoring Training

### Real-time Metrics
During training, you'll see:
- Training accuracy and loss
- Validation accuracy and loss
- Learning rate changes
- Phase transitions

### Generated Files
After training, check:
- `results/training_results/` - Training plots and CSVs
- `results/model_evaluation/` - Evaluation metrics
- `results/models/` - Saved model files

## 🧪 Testing and Evaluation

### Test Single Image
```bash
python src/predict.py --image_path "path/to/image.jpg"
```

### Test Multiple Images
```bash
python src/predict.py --image_dir "path/to/image/directory"
```

### Evaluate Model
```bash
python src/evaluate.py
```

## 🐛 Troubleshooting

### Common Issues

#### 1. CUDA/GPU Issues
```bash
# Check GPU availability
python -c "import tensorflow as tf; print('GPU available:', tf.config.list_physical_devices('GPU'))"
```

#### 2. Memory Issues
- Reduce batch size in `src/config.py`
- Use CPU training: `os.environ['CUDA_VISIBLE_DEVICES'] = '-1'`

#### 3. Import Errors
```bash
# Reinstall packages
pip install -r requirements.txt
```

#### 4. Dataset Issues
```bash
# Re-split dataset
python split_dataset.py
```

### Performance Tips
- Use GPU for faster training
- Increase batch size if you have more RAM
- Use mixed precision training for better performance
- Monitor system resources during training

## 📚 Understanding the Results

### Key Metrics
- **Test Accuracy:** 83.6% (main performance metric)
- **Validation Accuracy:** 81.2%
- **Precision:** 0.836
- **Recall:** 0.836
- **F1-Score:** 0.836

### Generated Plots
- Training history curves
- Confusion matrix
- ROC curves
- Precision-Recall curves
- F1-score analysis

## 🔄 Contributing Guidelines

### Code Structure
- Follow PEP 8 style guidelines
- Add docstrings to functions
- Use meaningful variable names
- Comment complex logic

### Testing Changes
- Test on small dataset first
- Verify accuracy doesn't drop
- Check all generated plots
- Update documentation if needed

### Git Workflow
```bash
# Create feature branch
git checkout -b feature/your-feature-name

# Make changes and commit
git add .
git commit -m "Description of changes"

# Push and create pull request
git push origin feature/your-feature-name
```

## 📞 Support and Contact

### Getting Help
- Check this roadmap first
- Review the README.md
- Check existing issues on GitHub
- Contact project maintainer

### Reporting Issues
When reporting issues, include:
- Operating system
- Python version
- Error messages
- Steps to reproduce
- Expected vs actual behavior

## 🎯 Next Steps

### For Collaborators
1. **Start with testing:** Use the pre-trained model first
2. **Understand the code:** Read through `src/` files
3. **Experiment:** Try different hyperparameters
4. **Contribute:** Add new features or improvements

### For Production Use
1. **Model optimization:** Convert to TensorFlow Lite
2. **Web deployment:** Create Flask/Django API
3. **Mobile app:** Integrate with mobile applications
4. **Cloud deployment:** Deploy on AWS/GCP/Azure

## 📋 Checklist for New Collaborators

- [ ] Clone repository
- [ ] Set up virtual environment
- [ ] Install required packages
- [ ] Test pre-trained model
- [ ] Run training pipeline
- [ ] Understand project structure
- [ ] Read documentation
- [ ] Set up development environment
- [ ] Make first contribution

---

**Happy Coding! 🚀**

*This roadmap will help you get started with the dermatology classification project. Feel free to ask questions or suggest improvements!*
