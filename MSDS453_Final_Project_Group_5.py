#!/usr/bin/env python
# coding: utf-8

# <div class="alert alert-info">
# 
# # MSDS453_Group5_Final_Project #
#     
# **Author:  
#           Aayush Gupta,
#           Faaiz Ahmed,
#           Paras Sehrawat
#           Pranav Joshi**
# 
# </div>
# 
# 

# ## Setup

# ### Import Libraries

# In[ ]:


# Core Python
import os
import time
from datetime import datetime
import random
import math

# Scientific and Data Libraries
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Scikit-learn Metrics and Utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error
)

# TensorFlow and Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import models, layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPool2D, BatchNormalization, Dropout, Flatten, Dense
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import to_categorical
import tensorflow.keras.backend as k
from collections import defaultdict
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam





# ### Mount Drive

# In[ ]:


# from google.colab import drive
# drive.mount('/content/gdrive')


# ### Create Directory

# In[ ]:


import os

dataset_path = './dataset'

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)
    print(f"Created dataset directory: {dataset_path}")
else:
    print(f"Dataset Directory already exists: {dataset_path}")
result_path = './Result'
if not os.path.exists(result_path):
    os.makedirs(result_path)
    print(f"Created Result directory: {result_path}")
else:
    print(f"Result Directory already exists: {result_path}")


# ### Get Dataset from kaggle

# #### Download dataset from kaggle

# In[ ]:


# get_ipython().system('mkdir -p ~/.kaggle')
# get_ipython().system('cp /content/gdrive/MyDrive/MSDS453/FinalProject/dataset/kaggle.json ~/.kaggle/')
# get_ipython().system('chmod 600 ~/.kaggle/kaggle.json')

# get_ipython().system('kaggle datasets download -d abdallahalidev/plantvillage-dataset')


# ### Unzip dataset

# In[ ]:


import zipfile
zip_path = './plantvillage-dataset.zip'
extract_dir = './dataset'

# Create extract_dir if it doesn't exist
if not os.path.exists(extract_dir):
    os.makedirs(extract_dir)
    print(f"Created extraction directory: {extract_dir}")
else:
    print(f"Extraction directory already exists: {extract_dir}")

# Extract only the 'color/' folder from the zip
# with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#     all_files = zip_ref.namelist()
#     print(all_files)
#     color_files = [f for f in all_files if f.startswith('plantvillage dataset/color/')]
#     print(color_files)
#     for file in color_files:
#         zip_ref.extract(file, extract_dir)

print(f"Extracted 'color' folder contents to: {extract_dir}")




# ### Rename folder

# In[ ]:


old_path = './dataset/plantvillage dataset'
new_path = './dataset/PlantVillage'

if os.path.exists(old_path):
    os.rename(old_path, new_path)
    print(f"Renamed folder to: {new_path}")
else:
    print(f"Folder not found: {old_path}")


# ## EDA

# ### Config

# In[ ]:


# config
DATA_DIR = './dataset/PlantVillage/color'
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32


# ### Helper Functions

# In[ ]:


def get_class_names(data_dir):
    return sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])

def get_sample_image_path(class_dir):
    for fname in os.listdir(class_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            return os.path.join(class_dir, fname)
    return None

def display_class_samples(data_dir, class_names):
    fig_cols = 4
    fig_rows = len(class_names) // fig_cols + 1
    fig, axes = plt.subplots(nrows=fig_rows, ncols=fig_cols, figsize=(16, 4 * fig_rows))
    axes = axes.flatten()

    for idx, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        img_path = get_sample_image_path(class_path)
        if img_path:
            img = Image.open(img_path)
            axes[idx].imshow(img)
            axes[idx].set_title(f"{class_name}\nSize: {img.size}")
            axes[idx].axis('off')
        else:
            axes[idx].set_title(f"{class_name}\nNo image found")
            axes[idx].axis('off')

    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    # plt.show()

def count_images_per_class(data_dir):
    class_counts = {}
    total_images = 0

    for class_name in sorted(os.listdir(data_dir)):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            count = len(image_files)
            class_counts[class_name] = count
            total_images += count

    return class_counts, total_images


def plot_class_distribution(class_counts):
    # Sort classes by count in descending order
    sorted_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=False)
    classes = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]

    plt.figure(figsize=(12, len(classes) * 0.4))
    bars = plt.barh(classes, counts, color='skyblue')
    plt.xlabel("Number of Images")
    plt.title("Image Count per Class in PlantVillage Dataset")

    # Annotate each bar with its count
    for bar in bars:
        width = bar.get_width()
        plt.text(width + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{width}', va='center', fontsize=8)

    plt.tight_layout()
    # plt.show()


# ### Class Details

# In[ ]:


class_counts, total_images = count_images_per_class(DATA_DIR)
print(f"Total images in dataset: {total_images}")
class_names = get_class_names(DATA_DIR)
print(f"Total classes: {len(class_names)}")
print("Class names:", class_names)


# ### Class Distribution

# In[ ]:


plot_class_distribution(class_counts)


# ### Sample Images

# In[ ]:


# Display one image per class with original size
display_class_samples(DATA_DIR, class_names)


# ## Split Dataset

# In[ ]:


import os
import shutil
import random
from sklearn.model_selection import train_test_split
from collections import defaultdict

def stratified_split_dataset(source_dir, dest_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"

    random.seed(seed)
    class_to_images = defaultdict(list)

    # Step 1: Collect image paths by class
    for class_name in sorted(os.listdir(source_dir)):
        class_path = os.path.join(source_dir, class_name)
        if os.path.isdir(class_path):
            for fname in os.listdir(class_path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    class_to_images[class_name].append(os.path.join(class_path, fname))

    # Step 2: Create destination folders
    for split in ['train', 'val', 'test']:
        for class_name in class_to_images:
            os.makedirs(os.path.join(dest_dir, split, class_name), exist_ok=True)

    # Step 3: Stratified split and copy
    for class_name, image_paths in class_to_images.items():
        train_and_val, test = train_test_split(image_paths, test_size=test_ratio, random_state=seed)
        train, val = train_test_split(train_and_val, test_size=val_ratio / (train_ratio + val_ratio), random_state=seed)

        for split_name, split_data in zip(['train', 'val', 'test'], [train, val, test]):
            for src_path in split_data:
                dst_path = os.path.join(dest_dir, split_name, class_name, os.path.basename(src_path))
                shutil.copy2(src_path, dst_path)

    print("Stratified split completed.")
source_dir = './dataset/PlantVillage/color'
dest_dir = './dataset/PlantVillage/split'

stratified_split_dataset(source_dir, dest_dir)


# ## Experiment

# #### Configuration

# In[ ]:


# config
DATA_DIR = './dataset/PlantVillage/split'
METRIC_DIR = './Result'
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
CSV_PATH = './Result/experiment_results.csv'


# #### Function to Load Dataset

# In[ ]:


def load_stratified_subset(base_dir, image_size=(128, 128), batch_size=32, seed=42, percent=100):
    assert 0 < percent <= 100, "percent must be between 0 and 100"
    random.seed(seed)

    def sample_class_images(class_dir, percent):
        all_images = [os.path.join(class_dir, fname) for fname in os.listdir(class_dir)
                      if fname.lower().endswith(('.jpg', '.jpeg', '.png'))]
        sample_size = math.ceil(len(all_images) * (percent / 100))
        return random.sample(all_images, sample_size)

    def build_dataset(split_dir):
        image_paths, labels = [], []
        class_names = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
        class_to_index = {name: idx for idx, name in enumerate(class_names)}

        for class_name in class_names:

            class_dir = os.path.join(split_dir, class_name)
            sampled = sample_class_images(class_dir, percent)

            image_paths.extend(sampled)
            labels.extend([class_to_index[class_name]] * len(sampled))

        path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
        label_ds = tf.data.Dataset.from_tensor_slices(labels)


        def preprocess(path):
            img = tf.io.read_file(path)
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.resize(img, image_size)
            return img

        image_ds = path_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        full_ds = tf.data.Dataset.zip((image_ds, label_ds))
        return full_ds.shuffle(len(full_ds)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = build_dataset(os.path.join(base_dir, 'train'))
    val_ds = build_dataset(os.path.join(base_dir, 'val'))
    test_ds = build_dataset(os.path.join(base_dir, 'test'))

    class_names = sorted([d for d in os.listdir(os.path.join(base_dir, 'train')) if os.path.isdir(os.path.join(base_dir, 'train', d))])
    return train_ds, val_ds, test_ds, class_names


# #### Function for Augmentation Block

# In[ ]:


def get_augmentation_layer(name=None):
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1)
    ], name=name)


# #### Function to Build  3 Layer CNN model with and without *regularization*

# In[ ]:


def build_3layer_cnn(input_shape, num_classes, use_augmentation=False):
    # Define input tensor
    inputs = layers.Input(shape=input_shape, name="input_layer")

    # Optional augmentation
    x = inputs
    if use_augmentation:
        x = get_augmentation_layer(name="augmentation")(x)

    # Rescaling
    x = layers.Rescaling(1./255, name="rescaling")(x)

    # Convolutional block 1
    x = layers.Conv2D(32, 3, activation='relu', name="conv2d_1")(x)
    x = layers.MaxPooling2D(name="maxpool_1")(x)

    # Convolutional block 2
    x = layers.Conv2D(64, 3, activation='relu', name="conv2d_2")(x)
    x = layers.MaxPooling2D(name="maxpool_2")(x)

    # Convolutional block 3
    x = layers.Conv2D(128, 3, activation='relu', name="conv2d_3")(x)

    # Dense block
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation='relu', name="dense_1")(x)
    outputs = layers.Dense(num_classes, activation='softmax', name="output")(x)

    # Build functional model
    model = models.Model(inputs=inputs, outputs=outputs, name="3layer_cnn")
    return model



def build_regularized_3layer_cnn(input_shape, num_classes, use_augmentation=False):
    # Define input tensor
    inputs = layers.Input(shape=input_shape, name="input_layer")

    # Optional augmentation
    x = inputs
    if use_augmentation:
        x = get_augmentation_layer(name="augmentation")(x)

    # Rescaling
    x = layers.Rescaling(1./255, name="rescaling")(x)

    # Convolutional block 1
    x = layers.Conv2D(32, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_1")(x)
    x = layers.MaxPooling2D(name="maxpool_1")(x)
    x = layers.Dropout(0.1, name="dropout_1")(x)

    # Convolutional block 2
    x = layers.Conv2D(64, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_2")(x)
    x = layers.MaxPooling2D(name="maxpool_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)

    # Convolutional block 3
    x = layers.Conv2D(128, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_3")(x)

    # Dense block
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation='relu',
                     kernel_regularizer=regularizers.l2(0.0001), name="dense_1")(x)
    x = layers.Dropout(0.3, name="dropout_3")(x)

    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax',
                           kernel_regularizer=regularizers.l2(0.0001), name="output")(x)

    # Build functional model
    model = models.Model(inputs=inputs, outputs=outputs, name="3layer_cnn_regularized")
    return model


# #### Function to Build  5 Layer CNN model with and without *regularization*

# In[ ]:


def build_5layer_cnn(input_shape, num_classes, use_augmentation=False):
    # Define input tensor
    inputs = layers.Input(shape=input_shape, name="input_layer")

    # Optional augmentation
    x = inputs
    if use_augmentation:
        x = get_augmentation_layer(name="augmentation")(x)

    # Rescaling
    x = layers.Rescaling(1./255, name="rescaling")(x)

    # Convolutional block 1
    x = layers.Conv2D(32, 3, activation='relu', name="conv2d_1")(x)
    x = layers.Conv2D(64, 3, activation='relu', name="conv2d_2")(x)
    x = layers.MaxPooling2D(name="maxpool_1")(x)

    # Convolutional block 2
    x = layers.Conv2D(128, 3, activation='relu', name="conv2d_3")(x)
    x = layers.Conv2D(256, 3, activation='relu', name="conv2d_4")(x)
    x = layers.Conv2D(512, 3, activation='relu', name="conv2d_5")(x)
    x = layers.MaxPooling2D(name="maxpool_2")(x)

    # Dense block
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, activation='relu', name="dense_1")(x)
    outputs = layers.Dense(num_classes, activation='softmax', name="output")(x)

    # Build functional model
    model = models.Model(inputs=inputs, outputs=outputs, name="5layer_cnn")
    return model

def build_regularized_5layer_cnn(input_shape, num_classes, use_augmentation=False):
    # Define input tensor
    inputs = layers.Input(shape=input_shape, name="input_layer")

    # Optional augmentation
    x = inputs
    if use_augmentation:
        x = get_augmentation_layer(name="augmentation")(x)

    # Rescaling
    x = layers.Rescaling(1./255, name="rescaling")(x)

    # Convolutional block 1
    x = layers.Conv2D(32, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_1")(x)
    x = layers.Conv2D(64, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_2")(x)
    x = layers.MaxPooling2D(name="maxpool_1")(x)
    x = layers.Dropout(0.1, name="dropout_1")(x)

    # Convolutional block 2
    x = layers.Conv2D(128, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_3")(x)
    x = layers.Conv2D(256, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_4")(x)
    x = layers.Conv2D(512, 3, activation='relu',
                      kernel_regularizer=regularizers.l2(0.0001), name="conv2d_5")(x)
    x = layers.MaxPooling2D(name="maxpool_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)

    # Dense block
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(0.0001), name="dense_1")(x)
    x = layers.Dropout(0.3, name="dropout_3")(x)

    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax',
                           kernel_regularizer=regularizers.l2(0.0001), name="output")(x)

    # Build functional model
    model = models.Model(inputs=inputs, outputs=outputs, name="5layer_cnn_regularized")
    return model



# ### Function to train the model and evalaute performance

# In[ ]:


import cv2

def get_img_array(img_path, size):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=size)
    array = tf.keras.preprocessing.image.img_to_array(img)
    array = np.expand_dims(array, axis=0)
    return array / 255.0

def make_gradcam_heatmap(img_array, model, layer_name, class_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(img_path, heatmap, alpha=0.4):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    return superimposed

def save_gradcam_report(img_path, model, layer_names, input_size, class_name, output_dir):
    img_array = get_img_array(img_path, input_size)
    original = cv2.imread(img_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    fig, axs = plt.subplots(1, len(layer_names) + 1, figsize=(5 * (len(layer_names) + 1), 5))
    axs[0].imshow(original)
    axs[0].set_title("Original")
    axs[0].axis('off')

    for i, layer_name in enumerate(layer_names):
        print(layer_name)
        heatmap = make_gradcam_heatmap(img_array, model, layer_name)
        overlay = overlay_heatmap(img_path, heatmap)
        axs[i + 1].imshow(overlay)
        axs[i + 1].set_title(f"Grad-CAM: {layer_name}")
        axs[i + 1].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{class_name}_gradcam.png")
    plt.savefig(save_path)
    plt.close()

def run_experiment(model_fn, model_name, use_augmentation,
                   train_ds, val_ds, test_ds,
                   class_names, input_shape, num_classes,
                   csv_path, data_dir, in_epoch=30):

    tag = f"{model_name}_{'aug' if use_augmentation else 'plain'}"
    print(f"\n🔧 Starting experiment: {tag}")

    print("Building model...")
    model = model_fn(input_shape, num_classes, use_augmentation)

    print("Compiling model...")
    optimizer = Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("Training the model...")
    start_train = time.time()
    
    # Callbacks
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1)
    ]
    
    history = model.fit(train_ds,
                        validation_data=val_ds,
                        epochs=in_epoch,
                        callbacks=callbacks,
                        verbose=1)
    end_train = time.time()
    print(f"Training completed in {round(end_train - start_train, 2)} seconds.")

    # ---- Evaluate on test set ----
    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    # ---- Predictions for detailed metrics ----
    print("Running predictions on test set...")
    start_pred = time.time()
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
    end_pred = time.time()
    print(f"Prediction completed in {round(end_pred - start_pred, 2)} seconds.")

    print("Generating evaluation metrics...")
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # ---- New fields ----
    layers = model_name[0]  # first character of model_name
    augmentation = "Yes" if use_augmentation else "No"
    regularization = "Yes" if "regularized" in model_name.lower() else "No"

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "name": tag,
        "layers": layers,
        "augmentation": augmentation,
        "regularization": regularization,
        "training_time": round(end_train - start_train, 2),
        "prediction_time": round(end_pred - start_pred, 2),
        "training_accuracy": history.history['accuracy'][-1],
        "validation_accuracy": history.history['val_accuracy'][-1],
        "training_loss": history.history['loss'][-1],
        "validation_loss": history.history['val_loss'][-1],
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "accuracy": report['accuracy'],
        "precision": report['weighted avg']['precision'],
        "recall": report['weighted avg']['recall'],
        "f1_score": report['weighted avg']['f1-score'],
        "rmse": rmse
    }

    print("Logging metrics to CSV...")
    df = pd.DataFrame([metrics])
    df.to_csv(csv_path, mode='a', header=not os.path.exists(csv_path), index=False)

    # ---- Accuracy & Loss plots ----
    print("Saving accuracy and loss plots...")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(history.history['accuracy'], label='Train')
    axs[0].plot(history.history['val_accuracy'], label='Val')
    axs[0].set_title(f'{tag} Accuracy')
    axs[0].legend()

    axs[1].plot(history.history['loss'], label='Train')
    axs[1].plot(history.history['val_loss'], label='Val')
    axs[1].set_title(f'{tag} Loss')
    axs[1].legend()

    plt.tight_layout()
    accuracy_path = os.path.join(METRIC_DIR, f"{tag}_accuracy.png")
    loss_path = os.path.join(METRIC_DIR, f"{tag}_loss.png")
    fig.savefig(accuracy_path)
    fig.savefig(loss_path)
    # plt.show()

    # ---- Confusion matrix ----
    print("Saving confusion matrix heatmap...")
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {tag}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    cm_path = os.path.join(METRIC_DIR, f"{tag}_confusionmatrix.png")

    plt.savefig(cm_path)
    # plt.show()
    cm_csv_path = os.path.join(METRIC_DIR, f"{tag}_confusionmatrix.csv")
    cm_df.to_csv(cm_csv_path)
    print(f"Confusion matrix saved to: {cm_csv_path}")

    #print("Saving trained model...")
    #model_path = os.path.join(METRIC_DIR, f"{tag}_model.h5")
    #model.save(model_path)
    #print(f" Model saved to {model_path}")

    return model


# ## Experiment with 30% Data

# #### Load the dataset

# In[ ]:


train_ds, val_ds, test_ds, class_names = load_stratified_subset(
    base_dir=DATA_DIR,
    image_size=(128, 128),
    batch_size=32,
    seed=42,
    percent=30  # Load 30% from each class in each split
)
input_shape = IMAGE_SIZE + (3,)
num_classes = len(class_names)


# #### Run the 3 Layer Model without Augmentation

# In[ ]:


# model=run_experiment(build_3layer_cnn, "3layer_cnn", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# #### Run the 5 Layer Model without Augmentation

# In[ ]:


model5=run_experiment(build_5layer_cnn, "5layer_cnn", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ### Run 3 layer model with Augmentation

# In[ ]:


model_aug=run_experiment(build_3layer_cnn, "3layer_cnn", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ### Run 5 layer model with Augmentation

# In[ ]:


model5_aug=run_experiment(build_5layer_cnn, "5layer_cnn", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# Run 3 Layer model with Regularization

# In[ ]:


model3_reg=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ### Run 5 Layer model with Regularization

# In[ ]:


model5_reg=run_experiment(build_regularized_5layer_cnn, "5layer_cnn_with_regularization", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ### Run 3 Layer model with Regularization and Augmentation

# In[ ]:


model3_reg_aug=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ### Run 5 Layer model with Regularization and Augmentation
# 
# 

# In[ ]:


model5_reg_aug=run_experiment(build_regularized_5layer_cnn, "5layer_cnn_with_regularization", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ### Impact of Augmentation , Regularization and # of Layers based on results

# In[ ]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("/content/gdrive/MyDrive/MSDS453/FinalProject/dataset/experiment_results.csv")

# --- Filter only dataset_proportion = 0.3 (future-proofing) ---
if "dataset_proportion" in df.columns:
    df = df[df["dataset_proportion"] == 0.3]

# Ensure augmentation and regularization are categorical
df["augmentation"] = df["augmentation"].astype("category")
df["regularization"] = df["regularization"].astype("category")

# Create 2x3 grid of subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Helper function to add labels
def add_labels(ax):
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.2f}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom',
                    fontsize=9, fontweight='bold')

# Metrics to plot
metrics = ["test_accuracy", "f1_score", "test_loss"]
titles = ["Test Accuracy", "F1-score", "Test Loss"]

# Plot for each layer (row)
for row_idx, layer_val in enumerate([3, 5]):
    df_layer = df[df["layers"] == layer_val]
    for col_idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[row_idx, col_idx]
        sns.barplot(
            data=df_layer,
            x="augmentation", y=metric,
            hue="regularization", ax=ax, errorbar=None
        )
        ax.set_title(f"{title} (Layers={layer_val})", fontweight="bold")
        ax.set_xlabel("Augmentation", fontweight="bold")
        ax.set_ylabel(title, fontweight="bold")
        add_labels(ax)

# Adjust layout and add overall title
fig.suptitle("Impact of Augmentation & Regularization for Layers=3 vs Layers=5 (dataset_proportion=0.3)",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()


# #### **Observation and Insights**

# - **Baseline (No Augmentation and No Regularization )**:
# The baseline model achieves a test accuracy of around 79% with an F1 score in the range of 0.78–0.79 and a loss of approximately 0.7. However, the gap between training accuracy (97%) and test accuracy (79%) highlights significant overfitting, making this configuration unstable for real-world deployment
# 
# - **Augmentation**: Introducing augmentation yields the strongest performance overall, with F1 scores reaching ~0.90, test accuracy between 89–91%, and loss reduced to ~0.32–0.36. These results demonstrate that augmentation improves generalization by exposing the model to diverse variations of the input data. Overfitting is substantially reduced, and the model learns more robust, transferable features, making this the most effective strategy among the tested configurations
# 
# - **Regularization Alone**: When regularization is applied without augmentation, the model underfits. F1 scores drop to ~0.66–0.76, accuracy falls to ~70–77%, and loss increases beyond 1.1. This suggests that the constraints imposed by regularization prevent the network from capturing sufficient discriminative features. Instead of balancing overfitting, the model struggles to learn meaningful representations, leading to weaker performance across all metrics.
# - **Augmentation + Regularization**: Combining augmentation with regularization unexpectedly produces the worst results, with F1 scores in the ~0.69–0.75 range, accuracy between ~71–76%, and loss values around 1.1–1.2. The model becomes over‑constrained, unable to leverage the benefits of augmentation. This configuration leads to underfitting, where the network fails to learn enough from the data despite being exposed to augmented samples, showing that the two techniques do not complement each other in this setup.
# - **Layers (3 vs 5)**:
# Across all experiments, 3‑layer CNNs consistently outperform 5‑layer CNNs in both F1 score and accuracy. The deeper 5‑layer networks do not translate into better performance; instead, they introduce additional complexity that does not yield meaningful gains. In this case, deeper isn’t better — the 3‑layer architecture strikes the right balance between capacity and generalization, making it the more effective choice.
# 
# 
# 

# #### **Summary**
# 
# | Configuration                  | Metrics (Approx.)                                   | Interpretation                                                                 |
# |--------------------------------|-----------------------------------------------------|--------------------------------------------------------------------------------|
# | **Baseline (No Aug, No Reg)**  | Accuracy ~79%, F1 ~0.78–0.79, Loss ~0.7             | Clear **overfitting**: train accuracy ~97% vs test ~79%. Model memorizes training data but fails to generalize. |
# | **Augmentation**               | Accuracy ~89–91%, F1 ~0.90, Loss ~0.32–0.36         | **Best performance**: strong generalization, reduced overfitting. Augmentation exposes model to diverse variations. |
# | **Regularization Alone**       | Accuracy ~70–77%, F1 ~0.66–0.76, Loss >1.1          | **Underfitting**: constraints prevent learning discriminative features. Model struggles to capture meaningful patterns. |
# | **Aug + Regularization**       | Accuracy ~71–76%, F1 ~0.69–0.75, Loss ~1.1–1.2      | **Worst performance**: over‑constrained, fails to leverage augmentation. Leads to underfitting and weak generalization. |
# | **Layers (3 vs 5)**            | 3‑layer CNN > 5‑layer CNN (higher F1 & accuracy)    | **Deeper isn’t better**: 5‑layer adds complexity without gains. 3‑layer strikes balance between capacity and generalization. |

# ### Interpretability

# In[ ]:


import pandas as pd

# Path to your results folder
base_path = "/content/gdrive/MyDrive/MSDS453/FinalProject/Result"

# Experiment names
experiments = {
    "best": "3layer_cnn_aug",
    "worst": "3layer_cnn_with_regularization_plain"
}

# Load confusion matrices
cm_best = pd.read_csv(f"{base_path}/{experiments['best']}_confusionmatrix.csv", index_col=0)
cm_worst = pd.read_csv(f"{base_path}/{experiments['worst']}_confusionmatrix.csv", index_col=0)

def compute_recall(cm):
    """Compute per-class recall from confusion matrix DataFrame."""
    true_pos = cm.values.diagonal()
    totals = cm.sum(axis=1).values
    recall = true_pos / totals
    return pd.Series(recall, index=cm.index)

# Compute recalls
recall_best = compute_recall(cm_best)
recall_worst = compute_recall(cm_worst)

# Top 2 best and worst classes for each configuration
top2_best = recall_best.sort_values(ascending=False).head(2)
worst2_best = recall_best.sort_values(ascending=True).head(2)

top2_worst = recall_worst.sort_values(ascending=False).head(2)
worst2_worst = recall_worst.sort_values(ascending=True).head(2)

print("=== Best Config (Augmentation) ===")
print("Top 2 classes (highest recall):")
print(top2_best, "\n")
print("Worst 2 classes (lowest recall):")
print(worst2_best, "\n")

print("=== Worst Config (Regularization Plain) ===")
print("Top 2 classes (highest recall):")
print(top2_worst, "\n")
print("Worst 2 classes (lowest recall):")
print(worst2_worst, "\n")


# In[ ]:


import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Paths
base_path = "/content/gdrive/MyDrive/MSDS453/FinalProject/Result"
img_base = "/content/gdrive/MyDrive/MSDS453/FinalProject/dataset/PlantVillage/split/test"

# Load confusion matrices
cm_aug = pd.read_csv(f"{base_path}/3layer_cnn_aug_confusionmatrix.csv", index_col=0)
cm_reg = pd.read_csv(f"{base_path}/3layer_cnn_with_regularization_plain_confusionmatrix.csv", index_col=0)

def compute_recall(cm):
    true_pos = cm.values.diagonal()
    totals = cm.sum(axis=1).values
    return pd.Series(true_pos / totals, index=cm.index)

recall_aug = compute_recall(cm_aug)
recall_reg = compute_recall(cm_reg)

# Top 2 best and worst classes for each model
top2_aug = recall_aug.sort_values(ascending=False).head(2).index.tolist()
worst2_aug = recall_aug.sort_values(ascending=True).head(2).index.tolist()

top2_reg = recall_reg.sort_values(ascending=False).head(2).index.tolist()
worst2_reg = recall_reg.sort_values(ascending=True).head(2).index.tolist()

print("Augmentation model - Best classes:", top2_aug)
print("Augmentation model - Worst classes:", worst2_aug)
print("Regularization model - Best classes:", top2_reg)
print("Regularization model - Worst classes:", worst2_reg)

# Utility: load one sample image from a class folder
def load_sample_image(class_name, target_size=(128,128)):
    folder = os.path.join(img_base, class_name)
    img_file = random.choice(os.listdir(folder))
    img_path = os.path.join(folder, img_file)
    img = image.load_img(img_path, target_size=target_size)
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0), img, img_path

# Activation maps function
def show_activation_maps(model, img_array, layer_names, title):
    activation_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(name).output for name in layer_names]
    )
    activations = activation_model.predict(img_array)
    fig, axes = plt.subplots(1, len(layer_names), figsize=(15,5))
    for i, act in enumerate(activations):
        axes[i].imshow(act[0,:,:,0], cmap="viridis")
        axes[i].set_title(f"{layer_names[i]}", fontweight="bold")
        axes[i].axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    # plt.show()

# Grad-CAM function
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Build a model that maps the input image to activations of the last conv layer + predictions
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Compute gradients of the target class wrt conv layer outputs
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]  # shape (H, W, channels)
    # Multiply each channel by its importance weight
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Normalize between 0 and 1
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    return heatmap  # returns a NumPy array

def show_gradcam(img, heatmap, title):
    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.imshow(heatmap, cmap="jet", alpha=0.4)
    plt.title(title, fontweight="bold")
    plt.axis("off")
    # plt.show()

# Example: visualize for one sample from each top/bottom class
layer_names = ["conv2d_1","conv2d_2","conv2d_3"]  # adjust to your actual conv layer names
last_conv_layer = "conv2d_3"                # adjust to your last conv layer name

for cls in top2_aug + worst2_aug + top2_reg + worst2_reg:
    img_array, img, path = load_sample_image(cls)
    print(f"Class: {cls}, Image: {path}")

    # Activation maps for model_aug
    show_activation_maps(model_aug, img_array, layer_names, f"Activation Maps (Aug) - {cls}")
    heatmap_aug = make_gradcam_heatmap(img_array, model_aug, last_conv_layer)
    show_gradcam(img, heatmap_aug, f"Grad-CAM (Aug) - {cls}")

    # Activation maps for model_reg
    show_activation_maps(model3_reg, img_array, layer_names, f"Activation Maps (Reg) - {cls}")
    heatmap_reg = make_gradcam_heatmap(img_array, model3_reg, last_conv_layer)
    show_gradcam(img, heatmap_reg, f"Grad-CAM (Reg) - {cls}")


# In[ ]:


import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Paths
base_path = "/content/gdrive/MyDrive/MSDS453/FinalProject/Result"
img_base = "/content/gdrive/MyDrive/MSDS453/FinalProject/dataset/PlantVillage/split/test"

# Load confusion matrices
cm_aug = pd.read_csv(f"{base_path}/3layer_cnn_aug_confusionmatrix.csv", index_col=0)
cm_reg = pd.read_csv(f"{base_path}/3layer_cnn_with_regularization_plain_confusionmatrix.csv", index_col=0)

def compute_recall(cm):
    true_pos = cm.values.diagonal()
    totals = cm.sum(axis=1).values
    return pd.Series(true_pos / totals, index=cm.index)

recall_aug = compute_recall(cm_aug)
recall_reg = compute_recall(cm_reg)

# Top 1 best and worst classes for each model
top1_aug = recall_aug.sort_values(ascending=False).head(1).index.tolist()
worst1_aug = recall_aug.sort_values(ascending=True).head(1).index.tolist()

top1_reg = recall_reg.sort_values(ascending=False).head(1).index.tolist()
worst1_reg = recall_reg.sort_values(ascending=True).head(1).index.tolist()

print("Augmentation model - Best class:", top1_aug)
print("Augmentation model - Worst class:", worst1_aug)
print("Regularization model - Best class:", top1_reg)
print("Regularization model - Worst class:", worst1_reg)

# Utility: load one sample image from a class folder
def load_sample_image(class_name, target_size=(128,128)):
    folder = os.path.join(img_base, class_name)
    img_file = random.choice(os.listdir(folder))
    img_path = os.path.join(folder, img_file)
    img = image.load_img(img_path, target_size=target_size)
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0), img, img_path


def show_activation_maps(model, img_array, layer_names, img, title):
    # Build activation model
    activation_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(name).output for name in layer_names]
    )
    activations = activation_model.predict(img_array)

    # Debug: Print activation stats for each layer
    for i, act in enumerate(activations):
        print(f"[DEBUG] {layer_names[i]} -> min: {act.min():.4f}, max: {act.max():.4f}, mean: {act.mean():.4f}")

    # Loop over channels 0, 1, 2
    for ch in range(3):
        fig, axes = plt.subplots(1, len(layer_names)+1, figsize=(20,5))

        # Original image first
        axes[0].imshow(img)
        axes[0].set_title("Original", fontweight="bold")
        axes[0].axis("off")

        # Activation maps for each layer at channel ch
        for i, act in enumerate(activations):
            if ch < act.shape[-1]:  # ensure channel exists
                axes[i+1].imshow(act[0,:,:,ch], cmap="viridis")
                axes[i+1].set_title(f"{layer_names[i]} (ch {ch})", fontweight="bold")
                axes[i+1].axis("off")
            else:
                axes[i+1].axis("off")
                axes[i+1].set_title(f"{layer_names[i]} (ch {ch}) - N/A", fontweight="bold")

        fig.suptitle(f"{title} - Channel {ch}", fontsize=14, fontweight="bold")
        # plt.show()

    # Debug: Print weight stats for each conv layer
    for lname in layer_names:
        weights = model.get_layer(lname).get_weights()[0]
        print(f"[DEBUG] Weights {lname} -> min: {weights.min():.4f}, max: {weights.max():.4f}, mean: {weights.mean():.4f}")

# Grad-CAM function
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)
    return heatmap

def show_gradcam(img, heatmap, title):
    fig, axes = plt.subplots(1, 2, figsize=(10,5))
    axes[0].imshow(img)
    axes[0].set_title("Original", fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(img)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.4)
    axes[1].set_title(title, fontweight="bold")
    axes[1].axis("off")
    # plt.show()

# Example: visualize for one sample from each top/bottom class
layer_names = ["conv2d_1","conv2d_2","conv2d_3"]  # adjust to your actual conv layer names
last_conv_layer = "conv2d_3"                      # adjust to your last conv layer name

for cls in top1_aug + worst1_aug + top1_reg + worst1_reg:
    img_array, img, path = load_sample_image(cls)
    print(f"Class: {cls}, Image: {path}")

    # Activation maps for model_aug
    show_activation_maps(model_aug, img_array, layer_names, img, f"Activation Maps (Aug) - {cls}")
    heatmap_aug = make_gradcam_heatmap(img_array, model_aug, last_conv_layer)
    show_gradcam(img, heatmap_aug, f"Grad-CAM (Aug) - {cls}")

    # Activation maps for model_reg
    show_activation_maps(model3_reg, img_array, layer_names, img, f"Activation Maps (Reg) - {cls}")
    heatmap_reg = make_gradcam_heatmap(img_array, model3_reg, last_conv_layer)
    show_gradcam(img, heatmap_reg, f"Grad-CAM (Reg) - {cls}")


# In[ ]:


for cls in top1_aug :
    img_array, img, path = load_sample_image(cls)
    print(f"Class: {cls}, Image: {path}")

    # Activation maps for model_aug
    show_activation_maps(model_aug, img_array, layer_names, img, f"Activation Maps (Aug) - {cls}")
    show_activation_maps(model3_reg, img_array, layer_names, img, f"Activation Maps (Reg) - {cls}")

    heatmap_aug = make_gradcam_heatmap(img_array, model_aug, last_conv_layer)
    show_gradcam(img, heatmap_aug, f"Grad-CAM (Aug) - {cls}")

    # Activation maps for model_reg

    heatmap_reg = make_gradcam_heatmap(img_array, model3_reg, last_conv_layer)
    show_gradcam(img, heatmap_reg, f"Grad-CAM (Reg) - {cls}")


# ## Experiment with 60% data

# ### Load 60% of Data

# In[ ]:


train_ds, val_ds, test_ds, class_names = load_stratified_subset(
    base_dir=DATA_DIR,
    image_size=(128, 128),
    batch_size=32,
    seed=42,
    percent=60  # Load 30% from each class in each split
)
input_shape = IMAGE_SIZE + (3,)
num_classes = len(class_names)


# ### Run 3 layer CNN

# In[ ]:


model_3_60=run_experiment(build_3layer_cnn, "3layer_cnn_60data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model_3_60_aug=run_experiment(build_3layer_cnn, "3layer_cnn_60data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model3_reg_60=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization_60data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model3_reg_aug_60=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization_60data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_60=run_experiment(build_5layer_cnn, "5layer_cnn_60_data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_60_aug=run_experiment(build_5layer_cnn, "5layer_cnn_60_data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_reg_60=run_experiment(build_regularized_5layer_cnn, "5layer_cnn_with_regularization_60_data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_reg_aug_60=run_experiment(build_regularized_5layer_cnn, "5layer_cnn_with_regularization_60_data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# ## Experiment with 100% data

# ### Load 100% of Data

# In[ ]:


train_ds, val_ds, test_ds, class_names = load_stratified_subset(
    base_dir=DATA_DIR,
    image_size=(128, 128),
    batch_size=32,
    seed=42,
    percent=100  # Load 30% from each class in each split
)
input_shape = IMAGE_SIZE + (3,)
num_classes = len(class_names)


# ### Run 3 layer CNN

# In[ ]:


model_3_all=run_experiment(build_3layer_cnn, "3layer_cnn_all_data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model_3_all_aug=run_experiment(build_3layer_cnn, "3layer_cnn_all_data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model3_reg_all=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization_all_data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model3_reg_aug_all=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization_all_data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR,30)


# In[ ]:


model5_all=run_experiment(build_5layer_cnn, "5layer_cnn_all_data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_aug_all=run_experiment(build_5layer_cnn, "5layer_cnn_all_data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_reg_all=run_experiment(build_regularized_5layer_cnn, "5layer_cnn_with_regularization_all_data", False, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR)


# In[ ]:


model5_reg_aug_all=run_experiment(build_regularized_5layer_cnn, "5layer_cnn_with_regularization_all_data", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR,30)


# ## Gradcam

# ### Load Data

# In[ ]:


train_ds, val_ds, test_ds, class_names = load_stratified_subset(
    base_dir=DATA_DIR,
    image_size=(128, 128),
    batch_size=32,
    seed=42,
    percent=3  # Load 30% from each class in each split
)
input_shape = IMAGE_SIZE + (3,)
num_classes = len(class_names)


# In[ ]:


model3_reg_aug_all=run_experiment(build_regularized_3layer_cnn, "3layer_cnn_with_regularization_all_data_functional", True, train_ds, val_ds, test_ds, class_names, input_shape, num_classes, CSV_PATH,METRIC_DIR,10)


# In[ ]:


import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# ---- Load your trained Sequential model ----
#seq_model = tf.keras.models.load_model(
 #   "/content/gdrive/MyDrive/MSDS453/FinalProject/Result/3layer_cnn_with_regularization_all_data_aug_model.h5",
  #  compile=False
#)
model=model3_reg_aug_all


# ---- Preprocess input image ----
img_path = "/content/gdrive/MyDrive/MSDS453/FinalProject/dataset/PlantVillage/color/Apple___Cedar_apple_rust/025b2b9a-0ec4-4132-96ac-7f2832d0db4a___FREC_C.Rust 3655.JPG"
img = tf.keras.preprocessing.image.load_img(img_path, target_size=(128, 128))
x = tf.keras.preprocessing.image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0

# ---- Forward pass ----
preds = model.predict(x)
pred_class = np.argmax(preds[0])

# ---- Grad-CAM Implementation ----
# Target the last conv layer
last_conv_layer = model.get_layer("conv2d_4")
second_last_conv_layer = model.get_layer("conv2d_3")

grad_model = tf.keras.models.Model(
    inputs=model.input,
    outputs=[last_conv_layer, model.output]
)

with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(x)
    loss = predictions[:, pred_class]

# Compute gradients
grads = tape.gradient(loss, conv_outputs)

# Global average pooling of gradients
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# Weight the conv outputs by importance
conv_outputs = conv_outputs[0]
heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

# Apply ReLU
heatmap = np.maximum(heatmap, 0)

# Normalize
heatmap /= np.max(heatmap)

# ---- Overlay Heatmap on Original Image ----
img = cv2.imread(img_path)
heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))   # FIXED
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)



# ---- Display ----
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

plt.subplot(1, 2, 2)
plt.title("Grad-CAM (conv2d_4)")
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.show()


# In[ ]:


import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# ---- Use your trained model ----
model = model3_reg_aug_all   # already compiled/trained Functional model

# ---- Preprocess input image ----
img_path = "/content/gdrive/MyDrive/MSDS453/FinalProject/dataset/PlantVillage/color/Apple___Cedar_apple_rust/025b2b9a-0ec4-4132-96ac-7f2832d0db4a___FREC_C.Rust 3655.JPG"
img = tf.keras.preprocessing.image.load_img(img_path, target_size=(128, 128))
x = tf.keras.preprocessing.image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0

# ---- Run once to build the model ----
_ = model(x)

# ---- Forward pass ----
preds = model.predict(x)
pred_class = np.argmax(preds[0])

# ---- Collect all Conv2D layers with valid outputs ----
conv_layers = [
    layer for layer in model.layers
    if isinstance(layer, tf.keras.layers.Conv2D) and layer.output is not None
]

# ---- Build grad_model with outputs of all conv layers ----
grad_model = tf.keras.models.Model(
    inputs=model.input,
    outputs=[layer.output for layer in conv_layers] + [model.output]
)

# ---- Compute Grad-CAM for each conv layer ----
with tf.GradientTape() as tape:
    outputs = grad_model(x)
    conv_outputs_list, predictions = outputs[:-1], outputs[-1]
    loss = predictions[:, pred_class]

# Compute gradients wrt each conv layer
grads_list = tape.gradient(loss, conv_outputs_list)

# ---- Generate heatmaps for each conv layer ----
img_orig = cv2.imread(img_path)
img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(20, 5))
plt.subplot(1, len(conv_layers)+1, 1)
plt.title("Original")
plt.imshow(img_orig)

for i, (conv_outputs, grads, layer) in enumerate(zip(conv_outputs_list, grads_list, conv_layers)):
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # ReLU
    heatmap = np.maximum(heatmap, 0)
    # Normalize
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    # Resize to original image size
    heatmap = cv2.resize(heatmap, (img_orig.shape[1], img_orig.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(cv2.cvtColor(img_orig, cv2.COLOR_RGB2BGR), 0.6, heatmap, 0.4, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    plt.subplot(1, len(conv_layers)+1, i+2)
    plt.title(f"Grad-CAM\n({layer.name})")
    plt.imshow(overlay)

plt.tight_layout()
plt.show()

