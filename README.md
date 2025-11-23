# Crop Disease Classification

This project implements and evaluates Convolutional Neural Networks (CNNs) for classifying plant diseases using the PlantVillage dataset. It explores various model architectures (3-layer vs. 5-layer), data augmentation, and regularization techniques to optimize performance.

## Project Overview

The goal is to build a robust image classification model capable of identifying crop diseases from leaf images. We conducted a systematic study comparing 8 different experimental configurations.

### Key Features
*   **Architectures:** 3-Layer CNN and 5-Layer CNN.
*   **Techniques:**
    *   **Data Augmentation:** Random flips, rotation, zoom, and contrast.
    *   **Regularization:** L2 Regularization and Dropout.
    *   **Learning Rate Scheduling:** `ReduceLROnPlateau` to optimize convergence.
*   **Dataset:** PlantVillage (Color images).

## Results Summary

We ran 8 experiments to evaluate the impact of depth, augmentation, and regularization.

| Experiment | Layers | Augmentation | Regularization | Test Accuracy | F1 Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `3layer_cnn_plain` | 3 | No | No | 82.93% | 0.8281 |
| `5layer_cnn_plain` | 5 | No | No | 84.59% | 0.8435 |
| `3layer_cnn_aug` | 3 | Yes | No | 87.23% | 0.8719 |
| **`5layer_cnn_aug`** | **5** | **Yes** | **No** | **95.09%** | **0.9508** |
| `3layer_cnn_reg` | 3 | No | Yes | 87.02% | 0.8671 |
| `5layer_cnn_reg_plain` | 5 | No | Yes | 84.39% | 0.8416 |
| `3layer_cnn_reg_aug` | 3 | Yes | Yes | 83.21% | 0.8310 |
| `5layer_cnn_reg_aug` | 5 | Yes | Yes | 91.32% | 0.9133 |

**Key Findings:**
*   **Best Model:** The **5-Layer CNN with Augmentation** achieved the highest accuracy (**95.09%**).
*   **Augmentation:** Significantly improved performance, especially for the deeper model, by preventing overfitting.
*   **Regularization:** While helpful for the 3-layer model, aggressive regularization combined with augmentation slightly hindered the 5-layer model compared to augmentation alone.

## Setup and Usage

### Prerequisites
*   Python 3.x
*   TensorFlow / Keras
*   NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
*   `kagglehub` (for downloading data)

### Installation
1.  Clone the repository:
    ```bash
    git clone https://github.com/dragonwarrior26/Crop-Disease-Classification.git
    cd Crop-Disease-Classification
    ```
2.  Install dependencies:
    ```bash
    pip install tensorflow numpy pandas matplotlib seaborn scikit-learn kagglehub
    ```

### Running the Experiments
1.  **Download Data:**
    The script is configured to download the PlantVillage dataset using `kagglehub` automatically if not present.
    ```bash
    python download_data.py
    ```

2.  **Train Models:**
    Run the main script to execute all experiments:
    ```bash
    python MSDS453_Final_Project_Group_5.py
    ```
    *Note: Training all models may take several hours.*

## Directory Structure
*   `MSDS453_Final_Project_Group_5.py`: Main script for training and evaluation.
*   `download_data.py`: Utility script to download and setup the dataset.
*   `Result/`: Contains training logs (`experiment_results.csv`) and plots (accuracy/loss curves, confusion matrices).
*   `dataset/`: Directory where the dataset is stored (excluded from git).

## Authors
*   Aayush Gupta
*   Faaiz Ahmed
*   Paras Sehrawat
*   Pranav Joshi
