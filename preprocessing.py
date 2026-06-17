"""
Preprocessing module for Sign Language Recognition.

This module contains all data preprocessing and augmentation functions
used across the project.
"""

import cv2
import numpy as np
from PIL import Image
from keras.preprocessing.image import ImageDataGenerator


def rescale_data(data, factor=1./255):
    """
    Rescale image data to the specified factor.
    
    Args:
        data: Input numpy array (could be 2D or 3D)
        factor: Scaling factor (default: 1/255)
    
    Returns:
        Scaled numpy array
    """
    return data.astype('float32') * factor


def one_hot_encode(labels, num_classes=26):
    """
    Convert labels to one-hot encoded format.
    
    Args:
        labels: 1D array of integer labels
        num_classes: Number of classes (default: 26)
    
    Returns:
        One-hot encoded 2D array
    """
    return np.eye(num_classes)[labels]


def reshape_1d_to_2d(data, rows=784, cols=28):
    """
    Reshape 1D data (e.g., flattened pixels) to 2D shape.
    
    Args:
        data: 1D numpy array
        rows: Number of rows
        cols: Number of columns
    
    Returns:
        Reshaped 2D numpy array
    """
    return data.reshape(-1, rows)


def resize_to_array(img, target_size=(28, 28)):
    """
    Resize an image to target size and return as numpy array.
    
    Args:
        img: PIL Image or numpy array (BGR format)
        target_size: Tuple (width, height)
    
    Returns:
        Resized image array
    """
    # Convert if PIL Image
    if isinstance(img, Image.Image):
        img = np.array(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif isinstance(img, np.ndarray) and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img = img.reshape()
    
    # Resize to target size
    img = cv2.resize(img, target_size)
    
    return img


def augment_data(rotation_range=0.2, shear_range=0.2, zoom_range=0.2, 
                 horizontal_flip=True):
    """
    Create and configure ImageDataGenerator for data augmentation.
    
    Args:
        rotation_range: Maximum rotation angle in degrees (around 0)
        shear_range: Shear intensity (0..1)
        zoom_range: Zoom intensity (0..1)
        horizontal_flip: Whether to allow horizontal flipping
    
    Returns:
        Configured ImageDataGenerator object
    """
    return ImageDataGenerator(
        rescale=1./255,
        rotation_range=rotation_range,
        shear_range=shear_range,
        zoom_range=zoom_range,
        horizontal_flip=horizontal_flip
    )


def test_data_generator(rescale_factor=1./255):
    """
    Create test data generator (no augmentation).
    
    Args:
        rescale_factor: Value to rescale images by (default: 1/255)
    
    Returns:
        Configured ImageDataGenerator object
    """
    return ImageDataGenerator(rescale=rescale_factor)


def preprocess_raw_image(img, target_size=(28, 28)):
    """
    Preprocess a raw image for CNN input.
    Conversions: BGR -> Gray -> Resize -> Reshape -> Expand dims
    
    Args:
        img: PIL Image or numpy array (BGR format)
        target_size: Tuple (width, height) for the image
    
    Returns:
        Preprocessed image ready for CNN input (shape: (1, height, width, channels))
    """
    # Convert if PIL Image
    if isinstance(img, Image.Image):
        img = np.array(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif isinstance(img, np.ndarray) and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img = np.array(img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize to target size
    img = cv2.resize(img, target_size)
    
    # Convert to single channel format (1, H, W)
    img = img.reshape(1, *target_size)
    
    # Expand dim
    img = np.expand_dims(img, axis=-1)
    
    return img.astype('float32')


# For backward compatibility with existing notebook code
class DataLoader:
    """
    Helper class to handle data loading and preprocessing from CSV.
    """
    @staticmethod
    def load_and_preprocess(X_data, y_labels, num_classes=26, 
                           dtype_normalize=True, reshape_type='2d'):
        """
        Load and preprocess data from tabular format.
        
        Args:
            X_data: 2D numpy array of features
            y_labels: 1D array of integer labels
            num_classes: Number of classes for one-hot encoding
            dtype_normalize: Whether to normalize data (divide by 255)
            reshape_type: '2d' for 784-dim or 'image' for (28, 28, 1)
        
        Returns:
            Tuple: (preprocessed_X, one_hot_y)
        """
        # Normalize if requested
        if dtype_normalize:
            X_data = X_data.astype('float32') / 255.0
        
        if reshape_type == '2d':
            X_data = reshape_1d_to_2d(X_data, rows=784)
        else:
            X_data = X_data.reshape(-1, 28, 28, 1)
        
        y_labels = one_hot_encode(y_labels, num_classes)
        
        return X_data, y_labels
