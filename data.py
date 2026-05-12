"""Data loading and preprocessing utilities for QCNN project.
"""
import os
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd


def is_image_file(filename: str) -> bool:
    ext = filename.lower()
    return ext.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))


def load_images_from_folder(folder: str, resize=(28, 28), grayscale=True):
    images = []
    frame_names = []
    for root, _, files in os.walk(folder):
        for fname in files:
            if not is_image_file(fname):
                continue
            path = os.path.join(root, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            if grayscale and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, resize)
            images.append(img.astype(np.float32) / 255.0)
            rel = os.path.relpath(path, folder)
            frame_names.append(rel.replace('\\', '/'))
    return np.array(images), frame_names


def load_train_frames(base_folder: str, resize=(28, 28)) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load training images. Expects `base_folder/original` and `base_folder/fake`.

    Returns (images, labels, frame_names).
    """
    images = []
    labels = []
    frame_names = []

    for label_name, label_value in [("original", 0), ("fake", 1)]:
        label_folder = os.path.join(base_folder, label_name)
        if not os.path.exists(label_folder):
            continue
        imgs, names = load_images_from_folder(label_folder, resize=resize, grayscale=True)
        images.append(imgs)
        labels.extend([label_value] * len(imgs))
        frame_names.extend([f"{label_name}/{n}" for n in names])

    if len(images) == 0:
        return np.array([]), np.array([]), []

    images = np.concatenate(images, axis=0)
    labels = np.array(labels, dtype=np.int64)

    # Ensure channel dimension
    if images.ndim == 3:
        images = np.expand_dims(images, axis=-1)

    return images, labels, frame_names


def load_test_frames(base_folder: str, resize=(28, 28)) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load test images from `base_folder/original` and `base_folder/fake`.
    """
    images = []
    labels = []
    frame_names = []

    for label_name, label_value in [("original", 0), ("fake", 1)]:
        label_folder = os.path.join(base_folder, label_name)
        if not os.path.exists(label_folder):
            continue
        imgs, names = load_images_from_folder(label_folder, resize=resize, grayscale=True)
        images.append(imgs)
        labels.extend([label_value] * len(imgs))
        frame_names.extend([f"{label_name}/{n}" for n in names])

    if len(images) == 0:
        return np.array([]), np.array([]), []

    images = np.concatenate(images, axis=0)
    labels = np.array(labels, dtype=np.int64)

    if images.ndim == 3:
        images = np.expand_dims(images, axis=-1)

    return images, labels, frame_names


def save_frame_csv(frame_names: List[str], labels: np.ndarray, out_path: str):
    df = pd.DataFrame({"frame_name": frame_names, "label": labels})
    df.to_csv(out_path, index=False)
