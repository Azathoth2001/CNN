# Computer Vision Projects based CNN Using PyTorch: MNIST & Cat/Dog Classification

This repository contains two distinct Computer Vision projects implemented using the **PyTorch** framework. Both projects demonstrate the end-to-end pipeline of deep learning: data preprocessing, model architecture design, training, persistence, and visualization.

---

## Project 1: MNIST Handwritten Digit Recognition

This project features a Convolutional Neural Network (CNN) designed to recognize the famous MNIST handwritten digit dataset (0-9).

### 1. Features

- **Automatic Dataset Management**: Automatically downloads the MNIST dataset and applies normalization.

- **Optimized Architecture**: Utilizes two Convolutional Layers for spatial feature extraction and two Fully Connected Layers for classification.

- **Hardware Acceleration**: Automatically detects and utilizes GPU (CUDA) if available; otherwise, defaults to CPU.

- **Model Persistence**: Saves the trained weights as a `.pth` file and demonstrates how to reload the model for inference.

- **Visual Analytics**: Generates a Loss Curve using Matplotlib to analyze model convergence. 

### 2. Model Architecture (`Example1`)

1. **Conv1**: 1 input channel, 10 output channels, 5x5 kernel.

2. **ReLU & MaxPool**: Activation and 2x2 max pooling.

3. **Conv2**: 10 input channels, 20 output channels, 3x3 kernel.

4. **Flatten (view)**: Flattens the 3D tensor into a 1D vector.

5. **FC1**: Reduces 2000 features to 500.

6. **FC2 (Output)**: Final layer with 10 units (digits 0-9).

### 3. Expected Results

- **Accuracy**: Typically **>98%** on the 10,000-image test set.

- **Visualization**: A line chart showing the training loss decreasing over iterations.

---

## Project 2: Cat vs. Dog Binary Classification

This project implements a deeper CNN to classify images of cats and dogs using a subset of the Kaggle "Cats vs. Dogs" competition dataset.

### 1. Dataset Information

The dataset consists of **10,028** randomly selected images from the Kaggle "Cat vs. Dog" challenge. The distribution is as follows:

| Category  | Training Set | Test Set | Total     |
|:--------- |:------------:|:--------:|:---------:|
| **Cat**   | 4000         | 1011     | 5011      |
| **Dog**   | 4005         | 1012     | 5017      |
| **Total** | **8005**     | **2023** | **10028** |

- **Preprocessing**: All images are resized to **224x224** pixels.

- **Labeling**: Files containing "cat" are labeled `0`, and "dog" are labeled `1`. 

### 2. Model Architecture (`Model_CatDog`)

1. **Features (Conv x4)**: Four layers of convolutions (3 $\rightarrow$ 64 $\rightarrow$ 128 $\rightarrow$ 128 $\rightarrow$ 256) with ReLU and MaxPool.

2. **Dropout**: Integrated dropout (0.5) to prevent overfitting.

3. **Classifier (FC x3)**: Three fully connected layers reducing features from 36,864 to 2048, then 512, and finally 2 output classes. 

### 3. Expected Results

- **Accuracy**: High classification accuracy on both training and test sets.

- **Visualization**: An automated **Training Loss Curve** generated via Matplotlib after 10 epochs.
  
  - *Note: You must close the plot window for the program to proceed to the final accuracy evaluation.*

### 4. Difference between v1.py and v2.py

These two versions of the program are completely identical in terms of core algorithms, dataset processing, and training logic. Their main difference lies in the coding style. Simply put, the second version (using nn.Sequential) is more professional, cleaner, and more in line with industry practices for defining complex models than the first version.
