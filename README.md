# 🌿 Tea Leaf Disease Identification Model

## 🎯 Overview

This repository contains the complete assets for a model designed to identify **eight distinct classes** of tea leaf conditions, including seven common diseases and a healthy class.

The key components are:

1.  **`tea_disease_model.keras`**: The final, saved Keras model weights.
2.  **`train.ipynb`**: The detailed Jupyter Notebook documenting the full training workflow.
3.  **`requirements.txt`**: List of Python dependencies for environment setup.


-----

## 📊 Model Performance Summary

The model was trained for **50 epochs** using a frozen MobileNetV2 base and achieved strong classification results, demonstrating its potential as an accurate, automated screening tool for tea crop health.

### 1\. Key Performance Metrics

A consolidated summary of the model's performance across the different dataset splits:

| Metric | Training Set | Validation Set |
| :--- | :--- | :--- |
| **Final Accuracy** | 92.0% | **88.0%** |
| **Final Loss** | 0.23 | **0.40** |

-----

### 2\. Model Artifacts and Configuration

| Characteristic | Value |
| :--- | :--- |
| **Model Architecture** | MobileNetV2 (Transfer Learning) |
| **Model File** | `tea_disease_model.keras` |
| **Input Shape** | `(256, 256, 3)` (H, W, Channels) |
| **Total Classes** | 8 |
| **Framework** | TensorFlow 2.x / Keras |

-----

### 3\. Identified Classes (8)

The model is trained to classify images into the following 8 categories:

  * `Anthracnose`
  * `algal leaf`
  * `bird eye spot`
  * `brown blight`
  * `gray light`
  * `healthy`
  * `red leaf spot`
  * `white spot`

-----

### 4\. Model Evaluation Charts

#### a. Loss and Accuracy Curve
<img src="./charts/loss_and_accuracy.png" width="60%" />

#### b. Confusion Matrix

<img src="./charts/confusion_matrix.png" width="60%" />

-----

### 5\. Detailed Classification Report

This report provides granular performance metrics (Precision, Recall, and F1-Score) for each of the 8 tea leaf disease classes on the test set.

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Anthracnose** | 0.89 | 1.00 | 0.94 | 8 |
| **algal leaf** | 0.73 | 1.00 | 0.84 | 8 |
| **bird eye spot** | 0.70 | 1.00 | 0.82 | 7 |
| **brown blight** | 1.00 | 0.80 | 0.89 | 15 |
| **gray light** | 1.00 | 0.56 | 0.71 | 9 |
| **healthy** | 1.00 | 1.00 | 1.00 | 8 |
| **red leaf spot** | 0.86 | 1.00 | 0.92 | 12 |
| **white spot** | 1.00 | 0.85 | 0.92 | 13 |
| **—** | **—** | **—** | **—** | **—** |
| **Accuracy** | | | **0.89** | **80** |
| **macro avg** | 0.90 | 0.90 | 0.88 | 80 |
| **weighted avg** | 0.91 | 0.89 | 0.88 | 80 |




-----

## 🛠️ Reproduction & Usage

### 1\. Environment Setup

Clone this repository and install all necessary packages using the provided `requirements.txt` file:

```bash
# It is highly recommended to use a Python virtual environment
git clone [https://github.com/AmayaDevindi/Tea-Leaf-Disease-Identification-Model]
cd [Tea-Leaf-Disease-Identification-Model]
pip install -r requirements.txt
```

### 2\. Dataset Download

The model was trained on a public dataset available on Kaggle. **You must download and structure this data locally** before running the `train.ipynb` notebook.

| Detail | Information |
| :--- | :--- |
| **Dataset Link** | [identifying-disease-in-tea-leafs - Kaggle](https://www.kaggle.com/datasets/shashwatwork/identifying-disease-in-tea-leafs) |
| **Data Citation** | Kimutai, Gibson; Förster, Anna (2022), “tea sickness dataset”, Mendeley Data, V2, doi: 10.17632/j32xdt2ff5.2 |


### 3\. Training and Evaluation

To review or re-run the training process:

```bash
jupyter notebook train.ipynb
```

The notebook contains the full code for:

  * Data loading and preprocessing.
  * Model architecture definition.
  * The 50-epoch training loop (`model.fit`).
  * Final evaluation using a Classification Report and Confusion Matrix.

### 4\. Making Predictions

You can load and use the saved model (`tea_disease_model.keras`) directly in any Python script:

```python
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np

# Load the trained model
model = load_model('tea_disease_model.keras')

# Define the classes in the order they were trained
CLASS_NAMES = ['Anthracnose', 'algal leaf', 'bird eye spot', 'brown blight', 'gray light', 'healthy', 'red leaf spot', 'white spot']

# Function to load and preprocess an image
def predict_image(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=(256, 256))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array = img_array / 255.0 # Normalize pixel values
    
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    
    print(f"Prediction: {CLASS_NAMES[np.argmax(score)]}")
    print(f"Confidence: {100 * np.max(score):.2f}%")

# Example usage:
# predict_image('path/to/a/new_tea_leaf_image.jpg') 
```

-----
