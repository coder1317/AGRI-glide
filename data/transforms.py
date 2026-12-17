"""Versioned RGB preprocessing, with one shared crop for both v3 branches."""
import cv2
import numpy as np
import torch

PAIRED_VERSION = "rgb-paired-v3"
LEGACY_NORM = dict(mean=[.485,.456,.406], std=[.229,.224,.225])


def crop_rgb(img):
    return cv2.resize(np.asarray(img), (256,256))[16:240,16:240].copy()


def normalize(img, norm):
    x = img.astype(np.float32)/255.0
    x = (x-np.asarray(norm["mean"]))/np.asarray(norm["std"])
    return torch.from_numpy(x.transpose(2,0,1)).float()


def augment(img):
    if np.random.rand() < .5:
        img = np.fliplr(img)
    if np.random.rand() < .2:
        img = np.flipud(img)
    return np.ascontiguousarray(img)


def paired_crop(img, training):
    crop = crop_rgb(img)
    return augment(crop) if training else crop


def _train(img):
    return normalize(crop_rgb(augment(np.asarray(img))), LEGACY_NORM)


def _val(img):
    return normalize(crop_rgb(img), LEGACY_NORM)


def get_train_transform():
    return _train


def get_val_transform():
    return _val
