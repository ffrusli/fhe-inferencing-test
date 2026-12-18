"""Pytorch Train and Test"""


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



# <<<<< ------------------- ORIGINAL TRAIN & TEST SCRIPT ------------------- >>>>>

# def train(model, device, train_loader, optimizer, model_name):
#     model.train() #in this way yhe model understands that is in training mode and not in testing mode
#     loss_list = [] #  creating list to hold loss per batch
#     correct_predictions = 0
#     total_images = 0
#     #  iterating through batches
#     for (images, labels) in train_loader:
#         images, labels = images.to(device), labels.to(device)
#         optimizer.zero_grad()
#         predictions = model(images)
#         correct_predictions += (torch.max(predictions, 1)[1] == labels).sum().item()
#         total_images += len(images)
#         #computing loss/how wrong our classifications are
#         if model_name in ["lenet5", "alexnet"]:
#             loss = torch.nn.CrossEntropyLoss()(predictions, labels)
#         elif model_name in ["snnlenet5", "snnlenet5bntt"]:
#             loss = torch.nn.functional.nll_loss(predictions, labels)
#         else:
#             print("Model name error")

#         loss.backward() #computing gradients, backward through the graph
#         optimizer.step() #optimizing weights
#         loss_list.append(loss.item()) #to memorize all the losses value

#     mean_loss = np.mean(loss_list)
#     accuracy = round(correct_predictions/total_images*100, 2)
#     return mean_loss, accuracy



# def test(model, device, test_loader, model_name):
#     model.eval() #testing mode state
#     test_loss = 0
#     loss_list = []
#     correct_predictions = 0
#     total_images = 0
#     with torch.no_grad():  # preventing gradient calculations since we will not be optimizing, we are in testing mode
#         for images, labels in test_loader:
#             images, labels = images.to(device), labels.to(device)
#             predictions = model(images)
#             correct_predictions += (torch.max(predictions, 1)[1] == labels).sum().item()
#             total_images += len(images)

#             if model_name in ["lenet5", "alexnet"]:
#                 loss = torch.nn.CrossEntropyLoss()(predictions, labels)
#             elif model_name in ["snnlenet5", "snnlenet5bntt"]:
#                 loss = torch.nn.functional.nll_loss(predictions, labels)
#             else:
#                 print("Model name error")
#             loss_list.append(loss.item())

#     mean_loss = np.mean(loss_list)
#     accuracy = round(correct_predictions / total_images * 100, 2)
#     return mean_loss, accuracy


# <<<<< ------------------- UPDATED TRAIN & TEST SCRIPT ------------------- >>>>>

# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from function_telegram_bot import telegram_bot_file, telegram_bot_image

# def plot_and_send(df_log, conf_matrix, run_dir, n_classes, model_name, send_telegram=True):
#     try:
#         # -- Plot accuracy/loss curves
#         fig, axs = plt.subplots(1, 2, figsize=(12,5))
#         axs[0].plot(df_log["epoch"], df_log["train_acc"], label="Train Acc")
#         axs[0].plot(df_log["epoch"], df_log["val_acc"], label="Val Acc")
#         axs[0].set_title("Accuracy"); axs[0].legend(); axs[0].set_xlabel("Epoch")
#         axs[1].plot(df_log["epoch"], df_log["train_loss"], label="Train Loss")
#         axs[1].plot(df_log["epoch"], df_log["val_loss"], label="Val Loss")
#         axs[1].set_title("Loss"); axs[1].legend(); axs[1].set_xlabel("Epoch")
#         acc_loss_path = f"{run_dir}/acc_loss.png"
#         fig.savefig(acc_loss_path); plt.close(fig)
#         if send_telegram: telegram_bot_image(acc_loss_path, "Accuracy/Loss curves")

#         # -- Plot confusion matrix as heatmap
#         fig, ax = plt.subplots(figsize=(8,6))
#         sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
#         ax.set_title("Confusion Matrix")
#         confmat_path = f"{run_dir}/confmat.png"
#         fig.savefig(confmat_path); plt.close(fig)
#         if send_telegram: telegram_bot_image(confmat_path, "Confusion Matrix")

#     except Exception as e:
#         print("Plotting failed:", str(e))

# def train(model, device, train_loader, optimizer, model_name, epoch=None):
#     model.train()
#     loss_list, correct_predictions, total_images, total_spikes = [], 0, 0, 0
#     for images, labels in train_loader:
#         images, labels = images.to(device), labels.to(device)
#         optimizer.zero_grad()
#         predictions = model(images)
#         # CrossEntropy for all (PolyReLU and PolyLIF support)
#         loss = torch.nn.CrossEntropyLoss()(predictions, labels)
#         correct_predictions += (predictions.argmax(1) == labels).sum().item()
#         total_images += len(images)
#         loss.backward()
#         optimizer.step()
#         loss_list.append(loss.item())
#     mean_loss = np.mean(loss_list)
#     accuracy = round(correct_predictions/total_images*100, 2)
#     return mean_loss, accuracy, 0  # spike count omitted (can add if SNN has .spike_count)

# def test(model, device, test_loader, model_name, return_preds=False):
#     model.eval()
#     loss_list, correct_predictions, total_images = [], 0, 0
#     y_true, y_pred, misclassified = [], [], []
#     with torch.no_grad():
#         for idx, (images, labels) in enumerate(test_loader):
#             images, labels = images.to(device), labels.to(device)
#             outputs = model(images)
#             preds = torch.argmax(outputs, 1)
#             correct_predictions += (preds == labels).sum().item()
#             total_images += len(images)
#             y_true.extend(labels.cpu().tolist())
#             y_pred.extend(preds.cpu().tolist())
#             for i in range(len(labels)):
#                 if preds[i] != labels[i]:
#                     misclassified.append([idx*test_loader.batch_size+i, int(labels[i]), int(preds[i])])
#             loss = torch.nn.CrossEntropyLoss()(outputs, labels)
#             loss_list.append(loss.item())
#     mean_loss = np.mean(loss_list)
#     accuracy = round(correct_predictions / total_images * 100, 2)
#     if return_preds:
#         return mean_loss, accuracy, 0, y_true, y_pred, misclassified
#     return mean_loss, accuracy, 0


#<<<<<<<<<<<<<<<<<< UPDATED 07:37 AM 31/05/2025, 06:44 AM 06/06/2025 >>>>>>>>>>>>>>>>>>>>
import time
import torch
import numpy as np
from sklearn.metrics import confusion_matrix

def poisson_spike_encoding(images, T): # <<<----- adding it on 06/06/2025 06:35 AM
    """
    Converts [B, C, H, W] images (normalized to [0,1]) into Poisson spike trains: [T, B, C, H, W]
    """
    B, C, H, W = images.shape
    images = images.clamp(0, 1)  # Ensure input is [0,1]
    rand_vals = torch.rand((T, B, C, H, W), device=images.device)
    img_exp = images.unsqueeze(0).expand(T, -1, -1, -1, -1)
    spikes = (rand_vals < img_exp).float()
    return spikes

def prepare_snn_input(images, model, model_name):
    """
    Ensures SNNs always receive [T, B, C, H, W] (float32) and DNNs [B, C, H, W] (float32)
    """
    images = images.float()  # <------ ENSURE float32!  (ALWAYS do this first)
    if model_name.startswith("snn"):
        if len(images.shape) == 4:
            T = model.num_steps if hasattr(model, 'num_steps') else 30
            images = images.unsqueeze(0).repeat(T, 1, 1, 1, 1)
        elif len(images.shape) == 5:
            pass
        else:
            raise ValueError(f"Input shape not recognized for SNN: {images.shape}")
    else:
        if len(images.shape) == 5:
            images = images[0]
    return images

def train(model, device, train_loader, optimizer, model_name, epoch=None):
    model.train()
    loss_list, correct_predictions, total_images = [], 0, 0
    total_spikes = 0

    total_forward_time = 0
    total_T_steps = 0

    # 1. Reset spike counters for all PolyLIF layers (at start of epoch)
    if hasattr(model, "reset_spikes"):
        model.reset_spikes()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device).long()

        # 2.5 Add Poisson Encoder to Inject spikes to snn, add on 06/06/2025 06:37 AM
        if model_name.startswith("snn"):
            T = model.num_steps if hasattr(model, 'num_steps') else 30
            images = poisson_spike_encoding(images, T)


        # 2. Shape handling (one-liner, always correct!)
        images = prepare_snn_input(images, model, model_name)
        if model_name.startswith("snn"):
            T = images.shape[0]
        else:
            T = 1

        if epoch == 0 and batch_idx == 0:
            print("[Loader] images dtype:", images.dtype, "min:", images.min().item(), "max:", images.max().item(), "mean:", images.mean().item(), "std:", images.std().item())

        optimizer.zero_grad()
        batch_start = time.time()
        predictions = model(images)
        batch_end = time.time()
        forward_time = batch_end - batch_start

        if model_name.startswith("snn"):
            total_forward_time += forward_time
            total_T_steps += T * images.shape[1]  # T * batch_size


        # DNN: [B, C], SNN: [T, B, C] -> take max over T (temporal dimension)
        if model_name.startswith("snn"):
            out = predictions.max(0)[0]
        else:
            out = predictions
        _, pred = torch.max(out, 1)
        correct_predictions += (pred == labels).sum().item()
        total_images += len(labels)

        if model_name.startswith("lenet5"):
            loss = torch.nn.CrossEntropyLoss()(out, labels)
        else:
            # SNN: NLL loss expects log-probabilities
            loss = torch.nn.functional.nll_loss(torch.log_softmax(out, dim=1), labels)
        loss.backward()
        optimizer.step()

        # Print output and grad stats for 1st batch of 1st epoch
        if epoch == 0 and batch_idx == 0:
            print("[Output] out mean:", out.mean().item(), "std:", out.std().item(), "min:", out.min().item(), "max:", out.max().item())
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    print("[Grad]", name, "grad mean:", param.grad.mean().item(), "grad std:", param.grad.std().item())
                    break

        loss_list.append(loss.item())
        # Print loss for the very first batch
        if epoch == 0 and batch_idx == 0:
            print(f"[Debug] loss.item(): {loss.item():.5f}")


        # 3. After each batch, sum spike counts and reset for next batch
        if model_name.startswith("snn"):
            batch_spikes = 0
            for attr in ["lif1", "lif2", "lif3", "lif4"]:
                l = getattr(model, attr, None)
                if l is not None and hasattr(l, "spike_count"):
                    batch_spikes += l.spike_count
                    l.spike_count = 0  # Reset for next batch
            total_spikes += batch_spikes

    mean_loss = np.mean(loss_list)
    accuracy = round(correct_predictions / total_images * 100, 2)
    avg_spikes = round(total_spikes / total_images, 2) if model_name.startswith("snn") else 0
    avg_time_per_T = total_forward_time / total_T_steps if total_T_steps > 0 else 0
    return mean_loss, accuracy, avg_spikes, avg_time_per_T

def test(model, device, test_loader, model_name):
    model.eval()
    loss_list, correct_predictions, total_images = [], 0, 0
    all_preds, all_targets = [], []
    error_samples = []
    total_spikes = 0

    total_forward_time = 0
    total_T_steps = 0

    # 1. Reset spike counters for all PolyLIF layers (at start of eval)
    if hasattr(model, "reset_spikes"):
        model.reset_spikes()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device).long()

            # 2.5 Add Poisson Encoder to Inject spikes to snn, add on 06/06/2025 06:37 AM
            if model_name.startswith("snn"):
                T = model.num_steps if hasattr(model, 'num_steps') else 30
                images = poisson_spike_encoding(images, T)

            # One-liner to handle SNN/DNN input shapes
            images = prepare_snn_input(images, model, model_name)
            if model_name.startswith("snn"):
                T = images.shape[0]
            else:
                T = 1

            batch_start = time.time()
            predictions = model(images)
            batch_end = time.time()
            forward_time = batch_end - batch_start

            if model_name.startswith("snn"):
                total_forward_time += forward_time
                total_T_steps += T * images.shape[1]

            if model_name.startswith("snn"):
                out = predictions.max(0)[0]
            else:
                out = predictions
            _, pred = torch.max(out, 1)
            correct_predictions += (pred == labels).sum().item()
            total_images += len(labels)

            if model_name.startswith("lenet5"):
                loss = torch.nn.CrossEntropyLoss()(out, labels)
            else:
                loss = torch.nn.functional.nll_loss(torch.log_softmax(out, dim=1), labels)
            loss_list.append(loss.item())

            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            for i in range(len(labels)):
                if pred[i] != labels[i]:
                    error_samples.append({"index": total_images - len(labels) + i, "true": int(labels[i]), "pred": int(pred[i])})

            # 3. After each batch, sum spike counts and reset for next batch
            if model_name.startswith("snn"):
                batch_spikes = 0
                for attr in ["lif1", "lif2", "lif3", "lif4"]:
                    l = getattr(model, attr, None)
                    if l is not None and hasattr(l, "spike_count"):
                        batch_spikes += l.spike_count
                        l.spike_count = 0  # Reset for next batch
                total_spikes += batch_spikes

    mean_loss = np.mean(loss_list)
    accuracy = round(correct_predictions / total_images * 100, 2)
    cm = confusion_matrix(all_targets, all_preds)
    avg_spikes = round(total_spikes / total_images, 2) if model_name.startswith("snn") else 0
    avg_time_per_T = total_forward_time / total_T_steps if total_T_steps > 0 else 0
    return mean_loss, accuracy, avg_spikes, cm, error_samples, avg_time_per_T