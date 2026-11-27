# Deep Learning & Generative AI — Study Notes

Personal study notes from a Deep Learning / Generative AI / Machine Learning course, expanded with my own deeper research, diagrams, and hands-on labs. Kept here so I can revise quickly and share with others.

> These notes started from course handbooks (SmartBridge / SkillWallet) and were extended with extra explanations, tables, and analogies while studying — including handwritten notes (scanned into [`handwritten-notes/`](./handwritten-notes)).

---

## Learning path at a glance

```mermaid
graph LR
    A[Neural nets] --> B[CNN]
    B --> C[Probability]
    C --> D[RNN/LSTM]
    D --> E[Transformers]
    E --> F[Autoregressive generation]
    F --> G[Autoencoders/VAE]
    G --> H[GANs & DCGANs]
    H --> I[Specialized GANs]
    I --> J[Diffusion Models]
    J --> K[LLMs & Multimodal AI]
```

---

## Structure

```
.
├── notes/
│   ├── 00-glossary.md                                    # Alphabetical glossary of all key terms
│   ├── 01-deep-learning-fundamentals.md                  # Perceptron, neurons, weights, bias, backprop, ANN/CNN/RNN
│   ├── 02-convolutional-neural-networks.md               # CNN architecture deep-dive + MNIST lab walkthrough
│   ├── 03-generative-ai-and-machine-learning.md          # GenAI, discriminative vs generative, 4 learning types, ML tasks
│   ├── 04-probability-fundamentals-and-llm-settings.md   # Probability, likelihood, prior/posterior, temperature/top-p
│   ├── 05-ml-practical-and-eda.md                        # ML lifecycle, Python libraries, 8-step EDA framework
│   ├── 06-lstm-and-sequence-models.md                    # LSTM architecture, sequence memory, limitations
│   ├── 07-transformers-and-autoregressive-models.md      # Transformers, attention, autoregressive generation
│   ├── 08-transformer-types-and-image-generation.md      # Encoder/Decoder types, Pixel RNN, Pixel CNN
│   ├── 09-autoencoders-and-vaes.md                       # Autoencoders, VAE, reparameterization, ELBO, KL divergence
│   ├── 10-TODO-probability-to-generative-ai-high-dimensional.md  # Stub — handbook not yet available
│   ├── 11-gans-and-dcgans.md                             # GAN minimax game, real/fake penalties, mode collapse, DCGAN
│   ├── 12-gan-architectures-and-image-translation.md     # Pix2Pix, CycleGAN, paired/unpaired data, cGAN, WGAN, StyleGAN
│   ├── 13-diffusion-models-and-ddpm.md                   # Forward/Reverse diffusion, DDPM 8-step loop, U-Net, LDM
│   └── 14-llms-prompt-tuning-and-multimodal-ai.md        # Generative vs discriminative, Transformers scaling, PEFT, Multimodal
├── notebooks/
│   ├── mnist-cnn-classification.ipynb                    # Hands-on CNN digit classifier (TensorFlow/Keras)
│   └── vae-mnist.ipynb                                   # Hands-on AE vs VAE lab — latent plots + digit generation (PyTorch)
├── handwritten-notes/                                    # Scanned/handwritten notes — see README inside
└── README.md
```

## Topics Covered

| Notes file | Key concepts |
|---|---|
| [Deep Learning Fundamentals](notes/01-deep-learning-fundamentals.md) | Perceptron · Neuron · Weights & Bias · Activation Functions · Forward/Backward Propagation · Optimizers · ANN vs CNN vs RNN |
| [Convolutional Neural Networks](notes/02-convolutional-neural-networks.md) | Conv layers · Pooling · Flatten · Feature hierarchy · Real-world CV applications · Full MNIST CNN walkthrough |
| [Generative AI & ML](notes/03-generative-ai-and-machine-learning.md) | Generative vs Discriminative models · Supervised/Unsupervised/Reinforcement/Self-Supervised Learning · Regression/Classification/Clustering |
| [Probability & LLM Settings](notes/04-probability-fundamentals-and-llm-settings.md) | Probability vs Likelihood · Prior vs Posterior (Bayesian intuition) · Temperature · Top-P · Knowledge cutoff |
| [ML Practical & EDA](notes/05-ml-practical-and-eda.md) | Standard ML lifecycle · pandas/NumPy/Matplotlib/Seaborn/Pickle · 8-step EDA framework |
| [LSTM & Sequence Models](notes/06-lstm-and-sequence-models.md) | LSTM architecture · Sequence memory · RNN limitations · Why we need Transformers |
| [Transformers & Autoregressive Models](notes/07-transformers-and-autoregressive-models.md) | Attention mechanism · Autoregressive modeling · Next-token prediction · Word generation |
| [Transformer Types & Image Generation](notes/08-transformer-types-and-image-generation.md) | Encoder/Decoder variants · Pixel RNN · Pixel CNN · Masked convolutions · Evolution summary |
| [Autoencoders & VAEs](notes/09-autoencoders-and-vaes.md) | Encoder/Decoder/Latent space · μ and σ · Gaussian latent · Reparameterization trick · Reconstruction loss · KL divergence · ELBO |
| [GANs & DCGANs](notes/11-gans-and-dcgans.md) | Adversarial game · Minimax objective · Real/Fake penalties · Mode collapse · DCGAN transposed convs & training loop |
| [GAN Architectures & Image Translation](notes/12-gan-architectures-and-image-translation.md) | Paired vs Unpaired data · Pix2Pix & U-Net · CycleGAN dual generators/discriminators · cGAN · WGAN · StyleGAN |
| [Diffusion Models & DDPM](notes/13-diffusion-models-and-ddpm.md) | Forward & Reverse Markov chains · 8-step training breakdown · U-Net noise predictor · Latent Diffusion (LDM) · Guided diffusion |
| [LLMs, Prompt Tuning & Multimodal AI](notes/14-llms-prompt-tuning-and-multimodal-ai.md) | Generative vs Discriminative mechanics · Transformers & GPU scaling · Enterprise LLMs · PEFT / Prompt Tuning · Native Multimodal AI |

## Hands-on Labs

1. [`notebooks/mnist-cnn-classification.ipynb`](notebooks/mnist-cnn-classification.ipynb) — a small CNN (Conv→Pool→Conv→Pool→Dense→Softmax) trained on MNIST, with visualizations of the raw data, training curves, a confusion matrix, and a fun step where you can upload your own handwritten digit for live prediction.

2. [`notebooks/vae-mnist.ipynb`](notebooks/vae-mnist.ipynb) — a side-by-side lab comparing a plain Autoencoder to a Variational Autoencoder on MNIST. Shows latent-space scatter plots (AE vs VAE), reconstruction quality, new digit generation by sampling from the latent space, and a 15×15 latent grid walk. Built with PyTorch.

## How to read this repo

If you're new to the topic, read in this order:

1. **Deep Learning Fundamentals** → the building blocks (neuron, weights, training loop)
2. **Generative AI & ML** → the bigger picture (learning paradigms, ML task types)
3. **Convolutional Neural Networks** → the image-specific architecture
4. **Probability Fundamentals** → the math intuition behind "confidence" and generation settings
5. **ML Practical & EDA** → how this actually gets built in code
6. **LSTM & Sequence Models** → understanding recurrent memory and its limits
7. **Transformers & Autoregressive Models** → attention, next-token prediction
8. **Transformer Types & Image Generation** → encoder/decoder variants, pixel-level generation
9. **Autoencoders & VAEs** → compressing data and generating from a latent space
10. **GANs & DCGANs** → adversarial dynamics, minimax game, and deep convolutional image synthesis
11. **GAN Architectures & Image Translation** → paired (Pix2Pix) vs unpaired (CycleGAN) translation, cGAN, WGAN, and StyleGAN
12. **Diffusion Models & DDPM** → denoising Markov chains, noise prediction, and Latent Diffusion
13. **LLMs, Prompt Tuning & Multimodal AI** → foundation models, PEFT soft prompts, and cross-modal reasoning

## Credits

Course material basis: SmartBridge / SkillWallet handbooks. Notes, diagrams-in-text, and explanations reorganized/expanded by me while studying.

## License

Feel free to use these notes for your own learning. Attribution appreciated but not required.
