# 🧠🔐 E2N2: Energy-Efficient, Secure and Privacy-Preserving Neural Network for Cloud Computation

Code for my Master's thesis (Erasmus Mundus Joint Master in IoT Cybersecurity, 2024–2025). It investigates spiking neural networks (SNNs) with Batch Normalization Through Time (BNTT) and low-degree polynomial activations, so that inference can be energy-efficient, robust to noise, and compatible with homomorphic encryption (BFV).

> 🎓 **Thesis:** *E2N2: Energy Efficient, Secure and Privacy Preserving Neural Network for Cloud Computation*, Mohd Faris Fikri Rusli, supervised by Dr. Farzad Nikfam, Prof. Maurizio Martina and Prof. Jean-Michel Dricot.

---

## 🔭 1. Project Overview

Edge AI and IoT devices often offload heavy machine-learning work to the cloud. That raises two problems at once: keeping inference **energy-efficient**, and keeping both the **input data and the trained model private** on an untrusted server.

This project builds on the SpyKing framework (Nikfam, 2024), which uses a Spiking LeNet5 and BFV homomorphic encryption. It does two things:

1. Adds **BNTT** to the SNN LeNet5 to improve accuracy, latency, spike count and noise robustness.
2. Replaces non-linear activations (ReLU, LIF) with **degree-2 polynomial approximations** (PolyReLU, PolyLIF). This removes the intermediate decrypt/re-encrypt step that SpyKing needed, so the fully connected (FC) layers can in principle be computed entirely on ciphertext.

The goal is not a state-of-the-art architecture. It is to measure what modern SNN training techniques add to a small, well-known, resource-efficient baseline, and to map where encrypted inference currently breaks down.

## 🎯 2. Research Objectives

- Compare a standard DNN (LeNet5) with a vanilla SNN (Spiking-LeNet5) on accuracy and latency.
- Measure what BNTT adds to SNN LeNet5 in accuracy, time steps, spike count and runtime.
- Estimate inference energy on GPU, using spike count as a proxy.
- Evaluate robustness to Gaussian noise injected into the test sets.
- Explore end-to-end encrypted inference with BFV and polynomial activations, and identify the practical limits.

## 🧪 3. Technical Approach

**🧩 Models** (all based on LeNet5):

| Model | Description |
|---|---|
| DNN LeNet5 | Standard CNN with ReLU |
| SNN Vanilla | Spiking-LeNet5 with Leaky Integrate-and-Fire (LIF) neurons, built with Norse |
| SNN BNTT | Spiking-LeNet5 with a BNTT layer before the membrane-potential integration |

**🏋️ Training:** 20 epochs, Adam, learning rate 0.001. SNN inputs use Poisson rate coding over 10–50 time steps. LIF parameters: τ_syn⁻¹ = 200, τ_mem⁻¹ = 100, v_leak = 0, v_th = 0.5, v_reset = 0.

**🗂️ Datasets:** MNIST, FashionMNIST, CIFAR10.

**🔌 Energy estimate:** measured on an NVIDIA A100 with an NVML-based meter, then modelled as `E ≈ P0·t + k·SpikeCount`, with P0 ≈ 46 W for DNN validation. The per-spike coefficient k is fitted per dataset and model.

**📡 Noise robustness:** additive Gaussian noise in pixel space with clipping (σ = 15/255 for MNIST and FashionMNIST, σ = 25/255 for CIFAR10). SNNs use T = 10.

**🔑 Encryption:**
- BFV scheme through [Pyfhel](https://github.com/ibarrondo/Pyfhel). Polynomial degree n = 8192, plaintext modulus t = 65537, ciphertext modulus chosen automatically by Pyfhel.
- Polynomial activations: PolyReLU `0.125x² + 0.5x`, PolyLIF `−0.10x² + 0.5x + 0.15`.
- Scope is the FC layers only. Encrypted convolution is out of scope with current high-level libraries.

## 🛠️ 4. Tools & Technologies

- 🐍 **Language / frameworks:** Python, PyTorch
- ⚡ **SNN library:** [Norse](https://norse.ai/docs/) (LIF neurons, Poisson/constant-current encoders)
- 🔐 **Homomorphic encryption:** Pyfhel (BFV)
- 🔋 **Energy metering:** NVML via `pynvml`
- ☁️ **Environment:** Google Colab Pro (NVIDIA A100 40 GB for training; high-RAM CPU instance for encrypted inference)

## 📁 5. Repository Structure

```
fhe-inferencing-test/
├── 📓 E2N2.ipynb                  # Main thesis code: models, training, evaluation, energy, noise robustness
├── 🔐 E2N2_Encrypt_Decrypt.ipynb  # Encryption and decryption pipeline (BFV, Pyfhel)
├── 🐍 function_dataset.py         # Dataset loading and preparation
├── 🐍 function_model.py           # Model definitions (LeNet5, Spiking-LeNet5, BNTT)
├── 🐍 function_traintest.py       # Training and testing loops
├── 🐍 function_encryption.py      # Encryption / decryption helpers (BFV, Pyfhel)
├── 🐍 function_global.py          # Global settings and shared helpers
├── 🐍 function_log.py             # Logging of results and metrics
├── 🐍 function_panda_csv.py       # Saving and reading results as CSV (pandas)
├── 🐍 function_plots.py           # Plots and figures
├── 🐍 function_telegram_bot.py    # Telegram notifications (optional)
├── 📄 telegram_bot.txt            # Placeholder for your own bot token and chat ID
└── 📄 README.md
```

> 🔑 **Telegram notifications (optional):** open `telegram_bot.txt` and replace `PASTE_YOUR_TELEGRAM_TOKEN_HERE` and `PASTE_YOUR_CHAT_ID_HERE` with your own bot token (from [@BotFather](https://t.me/BotFather)) and chat ID.

| Notebook | Purpose |
|---|---|
| 📓 `E2N2.ipynb` | Main thesis work: LeNet5 / SNN / SNN-BNTT training and evaluation, spike counts, energy estimation, Gaussian-noise robustness |
| 🔐 `E2N2_Encrypt_Decrypt.ipynb` | Encryption and decryption of the model and test data with BFV, polynomial-activation models, encrypted pre-FC computation |

## ⚙️ 6. Implementation & Experiments

1. 🔁 **Baseline replication.** Reproduce the SpyKing LeNet5 / Spiking-LeNet5 setup on MNIST, FashionMNIST and CIFAR10.
2. ➕ **BNTT integration.** Add BNTT to the SNN, then sweep time steps T ∈ {10, 20, 30, 40, 50}, logging accuracy, spike counts, and training and testing time.
3. 🔋 **Energy calibration.** Run a controlled, metered sweep (NVML) to extract P0 and the per-spike coefficient k, then estimate validation energy on 10,000 images.
4. 📡 **Noise robustness.** Evaluate clean vs. Gaussian-noisy test accuracy for all three models.
5. 🧮 **Polynomial activations.** Retrain LeNet5 (PolyReLU) and SNN BNTT at T = 10 (PolyLIF), and compare them to the plaintext baselines.
6. 🔒 **Encrypted inference.** Generate BFV keys and parameters, encrypt the inputs, and compute the front-end up to the FC-layer inputs on ciphertext.

## 📊 7. Results & Findings

### ✅ Accuracy (clean test set, %)

| Model | MNIST | FashionMNIST | CIFAR10 |
|---|---|---|---|
| DNN LeNet5 | 98.38 | 88.14 | 63.11 |
| SNN Vanilla (T=10) | 98.51 | 85.04 | 47.17 |
| SNN BNTT (T=10) | 🏆 **98.91** | 86.78 | 53.35 |

- BNTT improves on vanilla SNN accuracy on all three datasets.
- The vanilla SNN is slightly ahead of the DNN on MNIST, but behind on the harder datasets.
- LeNet5 is shallow by design, so CIFAR10 accuracy is modest for every model.

### ⚡ Spike counts and latency

- At T = 10, BNTT cuts the spike count substantially: MNIST 21,525 → 4,543, FashionMNIST 29,688 → 6,684, CIFAR10 30,261 → 14,393.
- Spike counts grow with the number of time steps for BNTT, so the benefit is clearest at low T. At higher T (30+), vanilla can show fewer spikes on some datasets.
- Training time dropped from about 35 s to 22–25 s per epoch-equivalent run, and MNIST test time from 3.49 s to about 2 s.

### 🔋 Estimated validation energy (10,000 images, T = 10)

| Model | CIFAR10 | FashionMNIST | MNIST |
|---|---|---|---|
| LeNet5 (DNN) | 133.86 J | 107.18 J | 105.80 J |
| SNN Vanilla | 366.03 J | 175.16 J | 189.34 J |
| SNN BNTT | 221.33 J | 193.87 J | 108.08 J |

On MNIST, BNTT brings SNN energy close to the DNN. On FashionMNIST and CIFAR10, longer runtimes offset part of the spike savings. A GPU is not event-driven neuromorphic hardware, so these are proxy estimates, not neuromorphic measurements.

### 🛡️ Robustness to Gaussian noise (accuracy %, clean → noisy)

| Model | MNIST | FashionMNIST | CIFAR10 |
|---|---|---|---|
| DNN LeNet5 | 98.38 → 92.71 | 88.14 → 28.53 | 63.11 → 14.92 |
| SNN Vanilla | 98.51 → 81.54 | 85.04 → 58.25 | 47.17 → 23.30 |
| SNN BNTT | 98.91 → 98.99 | 86.78 → 87.24 | 53.35 → 50.79 |

SNN BNTT is almost unaffected by this noise, the DNN loses the most on FashionMNIST and CIFAR10, and the vanilla SNN sits in between.

### 🧮 Polynomial activations (plaintext)

| Model | MNIST | FashionMNIST | CIFAR10 |
|---|---|---|---|
| LeNet5 (ReLU) | 98.38 | 88.14 | 63.11 |
| LeNet5 (PolyReLU) | 98.96 | 88.17 | 57.97 |
| SNN BNTT (LIF) | 98.91 | 86.78 | 53.35 |
| SNN BNTT (PolyLIF) | 93.46 | 80.89 | 36.83 |

PolyReLU is nearly free on MNIST and FashionMNIST. PolyLIF costs noticeably more accuracy, especially on CIFAR10.

### 🔒 Encrypted inference status

At the time of the thesis, the pipeline was operational up to the encrypted feature vectors: key generation, parameter selection, ciphertext packing, and the encrypted front-end computation, with parity checks against plaintext features. The encrypted FC matrix-vector multiplication did not yet produce numerically correct logits. The suspected causes were slot-alignment/packing, noise-budget and depth management, and activation evaluation order. This is therefore a **proof-of-concept**, not a working end-to-end encrypted classifier.

## 🚧 8. Limitations & Future Work

**⚠️ Limitations**
- LeNet5 is shallow, so CIFAR10 accuracy is low for all models.
- Energy figures are GPU-based estimates using spike count as a proxy.
- Pyfhel is CPU-only and does not support efficient encrypted convolution, so encryption is limited to the FC layers.
- The encrypted FC forward pass was not yet numerically correct at the time of writing.
- BFV has no practical bootstrapping, which caps the depth of the encrypted computation.
- Only Gaussian noise was tested, not gradient-based adversarial attacks such as FGSM.

**🚀 Future work**
- Programmable bootstrapping with TFHE (as in FHE-DiCSNN) to evaluate LIF directly on ciphertext.
- Efficient encrypted convolutions, with better packing and rotation strategies or CKKS-based approaches.
- GPU/FPGA acceleration for FHE.
- BNTT on deeper architectures (VGG-style) and larger datasets.
- Deployment on neuromorphic or edge hardware.

## 📚 9. References

1. F. Nikfam, *Security and Privacy in Artificial Intelligence*, PhD thesis, Politecnico di Torino, 2024. (SpyKing)
2. Y. Kim and P. Panda, "Revisiting Batch Normalization for Training Low-Latency Deep Spiking Neural Networks from Scratch," *Frontiers in Neuroscience*, vol. 15, 2021. (BNTT)
3. F. Nikfam, R. Casaburi, A. Marchisio, M. Martina, M. Shafique, "A Homomorphic Encryption Framework for Privacy-Preserving Spiking Neural Networks," *Information*, vol. 14, no. 10, 2023.
4. C. Pehle and J. E. Pedersen, "Norse – A deep learning library for spiking neural networks," 2021.
5. A. Ibarrondo and A. Viand, "Pyfhel: Python for Homomorphic Encryption Libraries," WAHC, 2021.
6. R. Gilad-Bachrach et al., "CryptoNets: Applying Neural Networks to Encrypted Data with High Throughput and Accuracy," ICML, 2016.
7. P. Li, H. Huang, T. Gao, J. Guo, J. Duan, "Efficient Privacy-Preserving Convolutional Spiking Neural Networks with FHE," 2023. (FHE-DiCSNN)
8. F. Boemer et al., "MP2ML: A Mixed-Protocol Machine Learning Framework for Private Inference," PPMLP, 2020.
9. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document Recognition," *Proc. IEEE*, 1998. (LeNet5)
10. N. Rathi et al., "Enabling Deep Spiking Neural Networks with Hybrid Conversion and Spike Timing Dependent Backpropagation," 2020.

## 🙏 Acknowledgements

Thanks to Prof. Mohammad Shafique, Dr. Alberto and Dr. Rachmad at NYU Abu Dhabi for proposing the topic, and to my supervisors Prof. Maurizo Martina and Dr. Farzad Nikfam in PoliTo for their guidance.

## 👤 Author

**Mohd Faris Fikri Rusli**: [github.com/ffrusli](https://github.com/ffrusli)
