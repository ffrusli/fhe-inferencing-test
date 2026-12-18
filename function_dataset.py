"""Dataset download and normalization"""


import datetime
import torch
import torchvision
import json
import cv2
import time
import pathlib
import PIL
import random
import os
import sys
import gzip
import numpy as np
import matplotlib.pyplot as plt

from torch import nn, optim
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
from torchvision.utils import make_grid, save_image
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.dataloader import DataLoader
from torch.utils.data import random_split
from tqdm.notebook import tqdm, trange
#from Pyfhel import Pyfhel, PyPtxt, PyCtxt
from pathlib import Path

# <<<<<<<<<<<<<<<<< ORIGINAL >>>>>>>>>>>>>>>>>>>

# # datasets normalization

# def dataset_selection(dataset_name, dataset_path, model_name = "lenet5", batch_size=256):
#     if dataset_name == "cifar10":
#         if model_name == "alexnet" or model_name == "snnalexnet":
#             transform = transforms.Compose([torchvision.transforms.ToTensor(), transforms.Resize((227,227)), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
#         else:
#             transform = transforms.Compose([torchvision.transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
#         train = torchvision.datasets.CIFAR10(root=dataset_path, train=True, download=True, transform=transform)
#         test = torchvision.datasets.CIFAR10(root=dataset_path, train=False, download=True, transform=transform)
#         n_classes = len(train.classes)

#     elif dataset_name == "mnist":
#         if model_name == "alexnet" or model_name == "snnalexnet":
#             transform = transforms.Compose([torchvision.transforms.ToTensor(), transforms.Resize((227,227)), transforms.Normalize((0.1307,), (0.3081,))])
#         else:
#             transform = transforms.Compose([torchvision.transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
#         train = torchvision.datasets.MNIST(root=dataset_path, train=True, download=True, transform=transform)
#         test = torchvision.datasets.MNIST(root=dataset_path, train=False, download=True, transform=transform)
#         n_classes = len(train.classes)

#     elif dataset_name == "fashion":
#         if model_name == "alexnet" or model_name == "snnalexnet":
#             transform = transforms.Compose([torchvision.transforms.ToTensor(), transforms.Resize((227, 227)), transforms.Normalize((0.1307,), (0.3081,))])
#         else:
#             transform = transforms.Compose([torchvision.transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
#         train = torchvision.datasets.FashionMNIST(root=dataset_path, train=True, download=True, transform=transform)
#         test = torchvision.datasets.FashionMNIST(root=dataset_path, train=False, download=True, transform=transform)
#         n_classes = len(train.classes)

#     else: print("dataset error, choose between: cifar10 - mnist - fashion")

#     return train, test, n_classes


#<<<<<<<<<<<<<<<<< UPDATED 05:37 AM 31/05/2025 >>>>>>>>>>>>>>>>>>>>

import torch
import torchvision
from torchvision import transforms

def dataset_selection(dataset_name, dataset_path, model_name="lenet5", batch_size=256, norm_mean=None, norm_std=None):
    # Define transforms depending on model type
    if model_name.startswith("snnlenet5bntt") or model_name.startswith("snnlenet5"):
        # SNN Vanilla or SNN+BNTT: NO input normalization, only ToTensor!
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x: x.float())
        ])
    else:
        # DNN (lenet5): Use normalization
        if dataset_name == "cifar10":
            norm_mean = (0.4914, 0.4822, 0.4465)
            norm_std = (0.2023, 0.1994, 0.2010)
        else:
            norm_mean = (0.1307,)
            norm_std = (0.3081,)
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(norm_mean, norm_std)
        ])

    if dataset_name == "cifar10":
        train = torchvision.datasets.CIFAR10(root=dataset_path, train=True, download=True, transform=transform)
        test = torchvision.datasets.CIFAR10(root=dataset_path, train=False, download=True, transform=transform)
        n_classes = 10
    elif dataset_name == "mnist":
        train = torchvision.datasets.MNIST(root=dataset_path, train=True, download=True, transform=transform)
        test = torchvision.datasets.MNIST(root=dataset_path, train=False, download=True, transform=transform)
        n_classes = 10
    elif dataset_name == "fashion":
        train = torchvision.datasets.FashionMNIST(root=dataset_path, train=True, download=True, transform=transform)
        test = torchvision.datasets.FashionMNIST(root=dataset_path, train=False, download=True, transform=transform)
        n_classes = 10
    else:
        raise ValueError("dataset error, choose between: cifar10 - mnist - fashion")
    return train, test, n_classes, norm_mean, norm_std


#<<<<<<<<<<<<< BELOW SCRIPT WAS AN ATTEMPT TO FINE TUNE SNN VANILLA, VIA INPUT-SCALING (OPTIMUM: 0.8) >>>>>>>>>>>>>>>

# import torch
# import torchvision
# from torchvision import transforms

# def dataset_selection(dataset_name, dataset_path, model_name="lenet5", batch_size=256, norm_mean=None, norm_std=None, input_scale=1.0):
#     # DNN: Use normalization
#     if model_name.startswith("lenet5"):
#         if dataset_name == "cifar10":
#             norm_mean = (0.4914, 0.4822, 0.4465)
#             norm_std = (0.2023, 0.1994, 0.2010)
#         else:
#             norm_mean = (0.1307,)
#             norm_std = (0.3081,)
#         transform = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize(norm_mean, norm_std)
#         ])
#     # SNN+BNTT: Only ToTensor (no scaling, no normalization)
#     elif model_name.startswith("snnlenet5bntt"):
#         transform = transforms.Compose([
#             transforms.ToTensor()
#         ])
#     # SNN vanilla: ToTensor + input scaling (no normalization)
#     elif model_name.startswith("snnlenet5"):
#         transform = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Lambda(lambda x: x * 0.8)
#         ])
#     else:
#         raise ValueError("Unknown model name for transform logic.")

#     # Dataset loading logic as before...
#     if dataset_name == "cifar10":
#         train = torchvision.datasets.CIFAR10(root=dataset_path, train=True, download=True, transform=transform)
#         test = torchvision.datasets.CIFAR10(root=dataset_path, train=False, download=True, transform=transform)
#         n_classes = 10
#     elif dataset_name == "mnist":
#         train = torchvision.datasets.MNIST(root=dataset_path, train=True, download=True, transform=transform)
#         test = torchvision.datasets.MNIST(root=dataset_path, train=False, download=True, transform=transform)
#         n_classes = 10
#     elif dataset_name == "fashion":
#         train = torchvision.datasets.FashionMNIST(root=dataset_path, train=True, download=True, transform=transform)
#         test = torchvision.datasets.FashionMNIST(root=dataset_path, train=False, download=True, transform=transform)
#         n_classes = 10
#     else:
#         raise ValueError("dataset error, choose between: cifar10 - mnist - fashion")
#     return train, test, n_classes, norm_mean, norm_std