# 🔄 GAN Architectures & Image-to-Image Translation

> Personal study notes — Pix2Pix, CycleGAN, paired vs unpaired training data, U-Net generators, Conditional GANs, WGAN, and StyleGAN.

---

## 1. Limitations of Standard GANs

While standard GANs and DCGANs are capable of synthesizing novel images, training and deploying them comes with distinct practical challenges:

1. **Mode Collapse:** The Generator discovers a few safe samples that consistently deceive the Discriminator and produces only a limited variety of outputs, ignoring the rich diversity of the dataset.
2. **Vanishing Gradient Problem:** When the Discriminator becomes too powerful too early in training, its loss drops to near zero, causing gradients to vanish. As a result, the Generator receives negligible feedback to update its weights.
3. **Lack of Object Monitoring or Temporal Tracking:** Standard GANs are designed to model static spatial distributions. They do not inherently track objects across frames or maintain temporal consistency in video sequences.
   - *Image generation:* Creates a realistic single snapshot of an object (e.g., a car).
   - *Object tracking:* Requires identification, localization, and temporal correspondence across continuous video frames.

To address these limitations and fulfill specialized tasks (like translating an image from one style to another), researchers developed targeted GAN architectures.

---

## 2. Overview of Specialized GAN Architectures

| GAN Architecture | Training Data / Input | Main Purpose & Advantage |
|---|---|---|
| **Standard GAN / DCGAN** | Random noise + real data | General unconditional data and image synthesis |
| **Pix2Pix** | Paired images | Supervised image-to-image translation |
| **CycleGAN** | Unpaired images | Unsupervised image translation across distinct domains without 1-to-1 pairs |
| **Conditional GAN (cGAN)** | Noise vector + condition / label | Guided, condition-controlled data generation |
| **Wasserstein GAN (WGAN)** | Noise + real data | Stabilizes training and mitigates vanishing gradients via Wasserstein distance |
| **StyleGAN** | Noise + style-based mapping network | High-resolution, photorealistic image synthesis with disentangled style control |

---

## 3. Types of Training Data: Paired vs. Unpaired

In image-to-image translation, the nature of available data dictates which architecture can be used.

```
PAIRED DATA (1-to-1 Correspondence):
[ Sketch of building ] ──────────────► [ Realistic photo of building ]
[ Black & white image ] ─────────────► [ Full-color image ]

UNPAIRED DATA (Domain Distributions):
[ Domain A: Collection of horses ]   [ Domain B: Collection of zebras ]
(No direct 1-to-1 match exists between individual horse and zebra images)
```

### 3.1 Paired Data
Paired data consists of two corresponding images that depict the exact same scene or subject in two different forms:
- **Input:** Black-and-white photograph.
- **Target:** Corresponding colorized photograph.
- **Other examples:** Architectural edge map $\to$ building photo; satellite image $\to$ road map; semantic segmentation map $\to$ street scene.
- **Key idea:** Every input sample has a specific ground-truth target. This enables direct supervised reconstruction losses.

### 3.2 Unpaired Data
Unpaired data consists of images from two different domains where no direct one-to-one correspondence exists:
- **Domain A:** A folder containing hundreds of horse photos.
- **Domain B:** A folder containing hundreds of zebra photos.
- You do not need photos of the exact same horse turned into a zebra. The model learns the general stylistic and structural distribution of Domain A and maps it into Domain B while preserving underlying object poses.

### 3.3 Paired vs. Unpaired Comparison

| Feature | Paired Data | Unpaired Data |
|---|---|---|
| **Image relationship** | Exact one-to-one correspondence | No direct one-to-one pairs |
| **Training input** | Input image and its explicit target | Random samples from Domain A and Domain B |
| **Dataset difficulty** | Expensive and labor-intensive to collect | Easy to collect from raw internet sets |
| **Primary architecture** | **Pix2Pix** | **CycleGAN** |

---

## 4. Pix2Pix GAN — Image Translation Using Paired Data

**Pix2Pix** is a conditional GAN framework designed for image-to-image translation using paired datasets.

```
Input Image (e.g., Sketch) ──► [ U-Net Generator ] ──► Translated Output (Realistic Photo)
                                        │
                                        ▼
                                [ Discriminator ] ◄── Real Photo (Target)
                                        │
                                        ▼
                                  Real or Fake?
```

### 4.1 U-Net Generator Architecture
Instead of an ordinary encoder-decoder (which forces all information through a tight bottleneck and loses fine spatial coordinates), Pix2Pix uses a **U-Net** architecture.

A U-Net consists of:
1. **Encoder:** Progressively downsamples the input image, compressing spatial dimensions to extract high-level feature representations.
2. **Bottleneck (Latent Space):** The most compact feature representation containing core semantic context.
3. **Decoder:** Progressively upsamples the latent representation using transposed convolutions to reconstruct the target image.
4. **Skip Connections:** Direct connections that concatenate low-level feature maps from each encoder layer straight to the corresponding decoder layer, preserving fine edges, textures, and exact spatial locations.

```
Input (256×256) ──────── Skip Connection ────────► Output (256×256)
   │                                                    ▲
   ▼ Conv / Downsample                        Upsample  │
[ 128×128 ] ──────────── Skip Connection ────────► [ 128×128 ]
   │                                                    ▲
   ▼ Conv / Downsample                        Upsample  │
[ 64×64 ] ────────────── Skip Connection ────────► [ 64×64 ]
   │                                                    ▲
   ▼ Conv / Downsample                        Upsample  │
[ 32×32 ] ────────────── Skip Connection ────────► [ 32×32 ]
   │                                                    ▲
   └──────────────► [ Latent Space (Bottleneck) ] ──────┘
```

### 4.2 The Role of Max-Pooling & Downsampling
Downsampling in the encoder reduces the spatial dimensions of feature maps. When using **Max-Pooling** (or strided convolutions):
- It selects the maximum activation value within each small window (e.g., $2 \times 2$):
  $$\max \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix} = 4$$
- **Why it matters:** It shrinks feature map dimensions, retains the most prominent activations (edges, corners), and enables the encoder to learn compact, invariant representations.

---

## 5. CycleGAN — Image Translation Using Unpaired Data

When paired datasets are unavailable or impossible to collect (e.g., transforming photos into Monet paintings, or horses into zebras), **CycleGAN** enables bidirectional domain mapping.

To translate between Domain A and Domain B without paired images, CycleGAN uses **two Generators** and **two Discriminators**.

```
                ┌───────────────────────────────────────┐
                │             Cycle 1 (Forward)         │
                │                                       │
  Real A (Horse) ──► [ Generator G_AB ] ──► Fake B ──► [ Discriminator D_B ]
        │                                    │
        │                                    ▼
        └────────────── [ Generator G_BA ] ◄─┘
                               │
                               ▼
                       Reconstructed Real A' (Cycle Consistency: A' ≈ A)
                └───────────────────────────────────────┘
```

```
                ┌───────────────────────────────────────┐
                │             Cycle 2 (Backward)        │
                │                                       │
  Real B (Zebra) ──► [ Generator G_BA ] ──► Fake A ──► [ Discriminator D_A ]
        │                                    │
        │                                    ▼
        └────────────── [ Generator G_AB ] ◄─┘
                               │
                               ▼
                       Reconstructed Real B' (Cycle Consistency: B' ≈ B)
                └───────────────────────────────────────┘
```

### 5.1 Why Does CycleGAN Need Two Generators?
Translation must work in both directions:
1. **Generator $G_{AB}$:** Converts an image from Domain A into Domain B (Horse $\to$ Zebra).
2. **Generator $G_{BA}$:** Converts an image from Domain B into Domain A (Zebra $\to$ Horse).

### 5.2 Why Does CycleGAN Need Two Discriminators?
Each domain has its own visual distribution that must be evaluated independently:
1. **Discriminator $D_A$:** Evaluates whether an image looks like a genuine Domain A image (horse).
2. **Discriminator $D_B$:** Evaluates whether an image looks like a genuine Domain B image (zebra).

### 5.3 Cycle Consistency Loss Intuition
If you translate an English sentence to French, and then translate the French sentence back to English, you should get back your original sentence:

$$A \xrightarrow{G_{AB}} \text{Fake } B \xrightarrow{G_{BA}} \hat{A} \approx A$$
$$B \xrightarrow{G_{BA}} \text{Fake } A \xrightarrow{G_{AB}} \hat{B} \approx B$$

Without cycle consistency, $G_{AB}$ could simply map every horse image to the exact same generic zebra image (mode collapse). Cycle consistency forces the network to preserve the specific pose, background, and identity of the original animal.

---

## 6. Conditional GAN (cGAN)

In a vanilla GAN, the generated output is purely determined by random noise $z$; you have no say in what category of image is produced.

A **Conditional GAN (cGAN)** adds a **condition vector $c$** (such as a class label, text tag, or attribute) to both the Generator and the Discriminator:
- **Generator input:** $(z, c)$ — generates an image conditioned on $c$ (e.g., "produce a shoe" vs. "produce a bag").
- **Discriminator input:** $(x, c)$ — verifies not only whether the image looks real, but also whether it **matches the condition $c$**.

---

## 7. Wasserstein GAN (WGAN)

Standard GAN training is notoriously brittle due to the Jensen-Shannon (JS) divergence used in the minimax loss. When the distributions of real and fake data do not overlap, JS divergence becomes constant, gradients vanish, and the Generator stops learning.

**WGAN** introduces the **Wasserstein distance (Earth Mover's Distance)** to measure the distance between probability distributions:
- Instead of a binary classification Discriminator, WGAN uses a **Critic** that outputs a continuous realness score.
- The Wasserstein distance provides smooth, non-zero gradients everywhere, even when distributions have zero overlap.
- Significantly improves training stability and provides a loss metric that correlates well with visual image quality.

---

## 8. StyleGAN

Developed by NVIDIA, **StyleGAN** rethinks the Generator architecture to achieve photorealistic image synthesis (famous for generating realistic human faces on *ThisPersonDoesNotExist.com*):
1. **Mapping Network:** Takes random noise $z$ and transforms it into an intermediate latent vector $w \in \mathcal{W}$. This untangles correlated attributes (e.g., disentangling hair length from gender).
2. **Style Modulation via AdaIN (Adaptive Instance Normalization):** Injects vector $w$ into different resolution layers of the synthesis network:
   - **Coarse layers ($4 \times 4$ to $8 \times 8$):** Controls high-level structure (pose, face shape, general hairstyle).
   - **Middle layers ($16 \times 16$ to $32 \times 32$):** Controls facial features, eye placement, expression.
   - **Fine layers ($64 \times 64$ to $1024 \times 1024$):** Controls micro-textures, skin pores, hair strands, lighting, and color tint.

---

## 9. Quick Revision

| Concept | Key Idea |
|---|---|
| **Paired data** | Input and target images have exact 1-to-1 correspondence (Pix2Pix) |
| **Unpaired data** | Two domain collections without direct pairs (CycleGAN) |
| **Pix2Pix** | Image-to-image translation using paired data and a U-Net Generator |
| **U-Net** | Encoder-decoder architecture with skip connections preserving fine spatial detail |
| **Max-Pooling** | Reduces spatial dimensions by extracting the strongest local activation |
| **CycleGAN** | Uses 2 Generators and 2 Discriminators with cycle consistency loss for unpaired translation |
| **Cycle consistency** | Translating $A \to B \to A$ must reconstruct the original image $A$ |
| **Conditional GAN** | Directs generation using explicit condition labels ($c$) fed to both $G$ and $D$ |
| **WGAN** | Uses Wasserstein distance to eliminate vanishing gradients and stabilize training |
| **StyleGAN** | Controls image generation across coarse, middle, and fine levels using a style-based mapping network |

**One-line recall:** Specialized GAN architectures address specific generative needs: Pix2Pix handles paired image translation via U-Net, CycleGAN performs unpaired translation using dual generators and cycle consistency, Conditional GAN steers synthesis with labels, WGAN stabilizes gradients using Earth Mover's distance, and StyleGAN enables multi-level control over photorealistic features.
