#  Plant Disease Detection using CNN

The **Plant Disease Detection using CNN** project aims to automatically identify plant leaf diseases from images using deep learning.  
It leverages **Convolutional Neural Networks (CNNs)** to classify leaves into categories such as *healthy* or *diseased* (e.g., early blight, late blight, etc.).  

The model is trained on the **PlantVillage dataset**, which contains thousands of images of plant leaves with different conditions.  
By analyzing image patterns like color, texture, and shape, the CNN learns to detect diseases accurately.

### Objectives
- Detect plant leaf diseases automatically using image classification.  
- Reduce manual inspection time for farmers and researchers.  
- Improve agricultural productivity through early detection.

###  Key Features
- End-to-end deep learning pipeline (data preprocessing → training → prediction).  
- Uses **TensorFlow/Keras** for CNN implementation.  
- Achieves over **90% training accuracy** and **94% validation accuracy**.  
- Easily adaptable to other crops by retraining with new images.  
- Can be integrated into mobile or web apps for real-time use.

### Expected Outcome
After training, the model can:
- Predict whether a plant is healthy or infected.
- Identify specific disease types (e.g., *Potato___Late_blight*).  
- Support smart agriculture and disease management systems.

###  Core Libraries
- **TensorFlow / Keras** — For building, training, and saving the CNN model.
- **NumPy** — For numerical operations and array manipulations.
- **Matplotlib** — For visualizing training accuracy and loss curves.
- **OS** — For handling file paths and directory operations.

### Image Processing
- **tensorflow.keras.preprocessing.image** — For loading and preprocessing plant images.
- **ImageDataGenerator** — For data augmentation (rotation, flipping, zooming) and automatic train-validation split.


## CNN Model Architecture

| Layer | Type                             | Parameters                |
| ----- | -------------------------------- | ------------------------- |
| 1     | Conv2D (32 filters, 3×3) + ReLU  | Feature extraction        |
| 2     | MaxPooling2D (2×2)               | Downsampling              |
| 3     | Conv2D (64 filters, 3×3) + ReLU  | Deeper feature extraction |
| 4     | MaxPooling2D (2×2)               | Downsampling              |
| 5     | Conv2D (128 filters, 3×3) + ReLU | High-level features       |
| 6     | MaxPooling2D (2×2)               | Downsampling              |
| 7     | Flatten                          | Convert 2D → 1D           |
| 8     | Dense (128 neurons, ReLU)        | Fully connected layer     |
| 9     | Dropout (0.5)                    | Prevent overfitting       |
| 10    | Dense (Softmax, 9 classes)       | Output layer              |


Optimizer: Adam
Loss: Categorical Crossentropy
Input Image Size: 128×128
Epochs: 15

## Training Results
Training Accuracy: ~90%
Validation Accuracy: ~94%
Model Saved As: plant_disease_cnn_model.keras
