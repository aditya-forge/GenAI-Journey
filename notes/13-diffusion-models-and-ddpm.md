# 🌫️ Diffusion Models & DDPM Architecture

> Personal study notes — forward and reverse diffusion Markov chains, DDPM 8-step training loop, U-Net noise prediction, Latent Diffusion (LDM), and guided diffusion.

---

## 1. Why Diffusion Models?

For years, generative image modeling was dominated by **Generative Adversarial Networks (GANs)** and **Variational Autoencoders (VAEs)**. However, both have fundamental trade-offs:

- **GAN Limitations:** Unstable adversarial minimax training, hyperparameter sensitivity, vanishing gradients, and **mode collapse** (failing to capture dataset variety).
- **VAE Limitations:** Tendency to produce **blurry images** due to loose latent space approximations and pixel-level L2/reconstruction losses.

**Diffusion models** have emerged as the state-of-the-art generative paradigm, surpassing previous architectures in both **sample quality** and **training stability**.

```
Model Comparison at a Glance:
┌─────────────────┬────────────────────────────────────────────────────────┐
│ GANs            │ Sharp images, but unstable training & mode collapse    │
├─────────────────┼────────────────────────────────────────────────────────┤
│ VAEs            │ Stable training, but blurry outputs & approximate loss │
├─────────────────┼────────────────────────────────────────────────────────┤
│ Diffusion (DDPM)│ Highly stable training, exceptional photorealism,      │
│                 │ full mode coverage (no adversarial min-max balancing)  │
└─────────────────┴────────────────────────────────────────────────────────┘
```

---

## 2. DDPM — Denoising Diffusion Probabilistic Models

Introduced by Jonathan Ho et al. in 2020, **DDPM (Denoising Diffusion Probabilistic Models)** forms the foundation of modern visual generative AI (including Stable Diffusion, Midjourney, and Imagen).

The core intuition:
1. **Destroy:** Systematically destroy image structure by gradually adding Gaussian noise over many time steps (Forward Process).
2. **Reconstruct:** Train a neural network to invert this process, progressively stripping away noise to synthesize clean data from pure noise (Reverse Process).

```
                  FORWARD DIFFUSION (q) — Systematic Noise Addition
     x_0        ────────►        x_t        ────────►        x_T
 (Clean Image)             (Noisy Image)             (Pure Gaussian Noise)
      ▲                                                       │
      └───────────────────────────────────────────────────────┘
                  REVERSE DIFFUSION (p_θ) — Learned Denoising
```

The lifecycle of a diffusion model is broken down into two distinct **Markov chains**:
- **Forward Diffusion Process ($q$):** A fixed mathematical process that turns real data into pure Gaussian noise.
- **Reverse Diffusion Process ($p_\theta$):** A learned generative process where a neural network denoises data step by step.

---

## 3. The 8-Step DDPM Training Breakdown

```
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                      DDPM 8-STEP TRAINING FLOWCHART                     │
  │                                                                         │
  │  1. Original Image (x_0)                                                │
  │       │                                                                 │
  │       ▼                                                                 │
  │  2. Forward Diffusion: Add random Gaussian noise at timestep t (ε)      │
  │       │                                                                 │
  │       ▼                                                                 │
  │  3. Noisy Image (x_t)                                                   │
  │       │                                                                 │
  │       ▼                                                                 │
  │  4. Select Noisy Image + Time Step: (x_t, t)                            │
  │       │                                                                 │
  │       ▼                                                                 │
  │  5. Diffusion Model: U-Net Neural Network                               │
  │       │                                                                 │
  │       ▼                                                                 │
  │  6. Predict Injected Noise: ε_θ(x_t, t)                                 │
  │       │                                                                 │
  │       ▼                                                                 │
  │  7. Calculate Loss: Compare True Noise ε vs Predicted Noise ε_θ         │
  │       │                                                                 │
  │       ▼                                                                 │
  │  8. Update Neural Network Weights via Backpropagation (Adam Optimizer)  │
  └─────────────────────────────────────────────────────────────────────────┘
```

### Step 1: Original Clean Image ($x_0$)
The original image $x_0$ is a clean sample from the training dataset (e.g., a photo of a cat). At this stage, it contains zero artificial noise.

### Step 2: Forward Diffusion
Forward diffusion gradually corrupts $x_0$ by injecting small amounts of Gaussian noise across $T$ discrete timesteps (commonly $T = 1000$):

> 🔍 **Transparent Glass Analogy:** Imagine viewing a clear picture through transparent glass. At step 1, a tiny smudge is added. At step 50, more disturbance appears. By step 1000, the glass is completely frosted and opaque — only static noise remains.

> ⚠️ **Key Concept:** Forward diffusion is **not performed by a neural network**. It is a fixed, non-trainable mathematical formula. Thanks to Gaussian math, we don't have to step through 1 to $t$ iteratively; we can sample $x_t$ at any arbitrary timestep $t$ directly in closed form:
> $$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

### Step 3: Noisy Images Sequence ($x_0 \to x_1 \to \dots \to x_T$)
As the timestep $t$ increases:
- $x_0$: Original clean image.
- $x_1$: Image with subtle noise.
- $x_{500}$: Intermediate state where structure is heavily degraded.
- $x_{1000} \approx \mathcal{N}(0, I)$: Complete isotropic Gaussian noise with all original features extinguished.

### Step 4: Select Noisy Image + Time Step ($x_t, t$)
During training, a random sample $x_0$ is chosen, a random integer timestep $t \in [1, T]$ is picked uniformly, noise $\epsilon$ is sampled, and the corrupted image $x_t$ is constructed. Both $x_t$ and the timestep $t$ are fed into the network.
- $x_t$ tells the network what the corrupted image looks like.
- $t$ tells the network how much noise is present.

### Step 5: Diffusion Model Backbone (U-Net)
The model uses an encoder-decoder **U-Net** architecture with skip connections. It takes the noisy image $x_t$ and conditioning timestep embedding $t$, processes features across spatial scales, and outputs a tensor of the exact same dimensions as $x_t$.

### Step 6: Predict Noise ($\epsilon_\theta(x_t, t)$)
Instead of predicting the clean image $x_0$ directly, the network is trained to predict the **exact noise vector $\epsilon$** that was injected at timestep $t$:

$$\epsilon_\theta(x_t, t)$$

Where:
- $\epsilon$: The true random noise.
- $\theta$: The learnable weights/parameters of the U-Net.
- $x_t$: The noisy image at timestep $t$.
- $t$: The current timestep.

### Step 7: Calculate Loss
We compare the ground-truth Gaussian noise $\epsilon$ with the network's predicted noise $\epsilon_\theta(x_t, t)$ using Mean Squared Error (MSE / L2 loss):

$$L_{\text{simple}}(\theta) = \mathbb{E}_{t, x_0, \epsilon} \left[ \| \epsilon - \epsilon_\theta(x_t, t) \|^2 \right]$$

- If predicted noise matches the actual noise, loss is minimal.
- If the prediction deviates, loss increases.

### Step 8: Update Neural Network Weights
Gradients are computed via backpropagation, and the optimizer (e.g., Adam) updates the U-Net's parameters $\theta$. Over millions of iterations across various images and timesteps, the model becomes an expert denoiser.

---

## 4. Key Architectural Components of DDPM

### 4.1 U-Net Backbone
- **Encoder:** Downsamples spatial dimensions while increasing feature depth, extracting global context from the noisy input.
- **Bottleneck (Latent Space):** Deepest layers holding a compact semantic representation of the image structure.
- **Decoder:** Progressively upsamples the feature maps back to the original image resolution.
- **Skip Connections:** Directly connect corresponding encoder and decoder layers, allowing fine structural spatial information to bypass the bottleneck.

### 4.2 Time Embeddings
Denoising behavior must dramatically change depending on the noise level:
- At **$t \approx 1000$** (pure noise), the network focuses on establishing broad global shapes and rough outlines.
- At **$t \approx 50$** (light noise), the network focuses on sharp edges, fine textures, and surface details.

To inform the network which phase it is in, the integer $t$ is mapped into a continuous vector using **sinusoidal positional embeddings** (similar to Transformers) and injected into every layer of the U-Net.

### 4.3 Why Predict Noise Instead of the Clean Image?
Predicting noise $\epsilon$ rather than $x_0$ offers major benefits:
1. **Mathematical Stability:** The target distribution for $\epsilon$ is always standard normal $\mathcal{N}(0, I)$ with zero mean and unit variance across all timesteps.
2. **Empirical Quality:** Ho et al. proved that predicting $\epsilon$ corresponds to a simplified variational bound that prevents blurry reconstructions and emphasizes visually salient features.

---

## 5. Modern Extensions of Diffusion

### 5.1 Latent Diffusion Models (LDM / Stable Diffusion)
Standard DDPM runs directly on high-resolution pixel space (e.g., $512 \times 512 \times 3$), which is computationally intensive and slow during both training and inference.

**Latent Diffusion Models (LDM)** solve this:
1. A pre-trained autoencoder (VAE) compresses images into a lower-dimensional latent space (e.g., 8× downsampling: $512 \times 512 \times 3 \to 64 \times 64 \times 4$).
2. The diffusion process (forward noise addition and reverse denoising) is performed **entirely within this latent space**.
3. Once denoised, the latent code is passed through the VAE decoder to reconstruct the full-resolution pixel image.
4. **Benefit:** Cuts computational cost and memory by over 90% while retaining high visual fidelity.

### 5.2 Guided Diffusion (Text-to-Image Steering)
To guide the denoising trajectory toward a specific text prompt or label:
- **Classifier Guidance:** Uses an auxiliary classifier's gradients $\nabla_x \log p(y|x)$ to bias sampling toward class $y$.
- **Classifier-Free Guidance (CFG):** Trains a single diffusion model with both conditioned $(x, c)$ and unconditioned $(x, \emptyset)$ inputs. During sampling, the noise prediction is pushed in the direction of the prompt:
  $$\tilde{\epsilon}_\theta(x_t, c) = \epsilon_\theta(x_t, \emptyset) + s \cdot (\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \emptyset))$$
  Where $s > 1$ is the guidance scale.

---

## 6. Quick Revision

| Concept | Key Idea |
|---|---|
| **Forward Diffusion** | Fixed mathematical process adding Gaussian noise step by step ($x_0 \to x_T$) |
| **Reverse Diffusion** | Learned generative process denoising step by step from pure noise ($x_T \to x_0$) |
| **DDPM** | Denoising Diffusion Probabilistic Models (Ho et al., 2020) |
| **U-Net** | Neural network backbone with encoder, decoder, and skip connections |
| **Time Embeddings** | Sinusoidal vectors that inform the U-Net of the current timestep $t$ |
| **Noise Prediction ($\epsilon_\theta$)** | Network predicts the added noise rather than the clean image for stability |
| **Loss Function** | MSE between actual Gaussian noise $\epsilon$ and predicted noise $\epsilon_\theta(x_t, t)$ |
| **Latent Diffusion (LDM)** | Performs diffusion in compressed latent space to drastically reduce compute |
| **Guided Diffusion** | Uses text prompts or conditions to steer the denoising trajectory |

**One-line recall:** DDPM creates high-fidelity images by inverting a forward Gaussian noise corruption process with a U-Net trained to predict added noise at each timestep, while Latent Diffusion accelerates this by operating in compressed latent space.
