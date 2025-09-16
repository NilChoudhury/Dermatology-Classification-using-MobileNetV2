"""
MobileNet model architecture for dermatology classification
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2
import config

def create_mobilenet_model(input_shape=(224, 224, 3), num_classes=8, dropout_rate=0.2, l2_reg=1e-4):
    """
    Create MobileNetV2 model with custom classification head
    
    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        dropout_rate: Dropout rate for regularization
        l2_reg: L2 regularization factor
    
    Returns:
        model: Compiled MobileNetV2 model
        base_model: Base MobileNetV2 model for fine-tuning
    """
    
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Add custom classification head
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    
    # Global average pooling
    x = GlobalAveragePooling2D()(x)
    
    # Batch normalization
    x = BatchNormalization()(x)
    
    # Dense layers with dropout
    x = Dense(512, activation='relu', kernel_regularizer=l2(l2_reg))(x)
    x = Dropout(dropout_rate)(x)
    
    x = Dense(256, activation='relu', kernel_regularizer=l2(l2_reg))(x)
    x = Dropout(dropout_rate)(x)
    
    # Output layer
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create model
    model = Model(inputs, outputs)
    
    return model, base_model

def compile_model(model, learning_rate=0.0001, optimizer='adam', weight_decay=1e-4):
    """
    Compile model with optimizer and loss function
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate
        optimizer: Optimizer type ('adam', 'sgd', 'adamw')
        weight_decay: Weight decay for regularization
    
    Returns:
        model: Compiled model
    """
    
    if optimizer.lower() == 'adam':
        opt = tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=config.BETA_1,
            beta_2=config.BETA_2,
            epsilon=config.EPSILON
        )
    elif optimizer.lower() == 'adamw':
        opt = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            beta_1=config.BETA_1,
            beta_2=config.BETA_2,
            epsilon=config.EPSILON
        )
    elif optimizer.lower() == 'sgd':
        opt = tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=True
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer}")
    
    # Compile model
    model.compile(
        optimizer=opt,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.TopKCategoricalAccuracy(k=config.TOP_K_ACCURACY, name='top_3_accuracy'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    
    return model

def unfreeze_layers(base_model, num_layers_to_unfreeze=20):
    """
    Unfreeze last N layers of base model for fine-tuning
    
    Args:
        base_model: Base MobileNetV2 model
        num_layers_to_unfreeze: Number of layers to unfreeze from the end
    
    Returns:
        base_model: Modified base model
    """
    
    # Make base model trainable
    base_model.trainable = True
    
    # Freeze all layers except the last N
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    
    return base_model

def get_model_summary(model):
    """
    Print model summary and parameter counts
    
    Args:
        model: Keras model
    """
    
    print("=" * 60)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 60)
    
    # Total parameters
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    print("=" * 60)
    
    # Model summary
    model.summary()
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': non_trainable_params
    }
