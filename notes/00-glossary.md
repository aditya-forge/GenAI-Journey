# Glossary of Deep Learning and Generative AI Terms

An alphabetical reference for all key terms across the study notes. Each entry links to the note where it is explained in more detail.

---

**Activation function** — A function applied to a neuron's output that introduces non-linearity, enabling the network to learn complex patterns. Common types: Sigmoid, ReLU, Softmax. [Notes 01](01-deep-learning-fundamentals.md)

**Attention** — A mechanism in Transformers that lets the model directly connect and weigh the importance of any two positions in a sequence, regardless of distance. [Notes 07](07-transformers-and-autoregressive-models.md)

**Autoencoder** — A neural network trained to compress input data into a latent representation (encoder) and then reconstruct the original (decoder). [Notes 09](09-autoencoders-and-vaes.md)

**Autoregressive** — A modeling approach where the next value in a sequence is predicted from previous values. Used in language models and image generation (Pixel RNN/CNN). [Notes 07](07-transformers-and-autoregressive-models.md), [Notes 08](08-transformer-types-and-image-generation.md)

**Bias** — A learnable offset added to a neuron's weighted sum, giving the model flexibility to shift its output independent of the inputs. [Notes 01](01-deep-learning-fundamentals.md)

**CycleGAN** — A GAN architecture for image-to-image translation across two domains using unpaired data, powered by dual generators, dual discriminators, and cycle consistency loss. [Notes 12](12-gan-architectures-and-image-translation.md)

**DCGAN (Deep Convolutional GAN)** — A GAN architecture that replaces fully connected layers with convolutional and transposed-convolutional layers to capture 2D spatial features. [Notes 11](11-gans-and-dcgans.md)

**DDPM (Denoising Diffusion Probabilistic Models)** — A foundational diffusion architecture that learns to synthesize data by inverting a forward Gaussian noise corruption process using a trained U-Net denoiser. [Notes 13](13-diffusion-models-and-ddpm.md)

**Decoder** — The part of an autoencoder, VAE, or generator network that maps from a compact latent representation back to the data space to produce reconstructions or generated outputs. [Notes 09](09-autoencoders-and-vaes.md), [Notes 11](11-gans-and-dcgans.md), [Notes 12](12-gan-architectures-and-image-translation.md)

**Diffusion model** — A generative model that creates high-fidelity data by systematically corrupting data with noise and learning to reverse the corruption step by step. [Notes 13](13-diffusion-models-and-ddpm.md)

**Discriminator** — The neural network in a GAN that acts as an evaluator or critic, learning to distinguish real training samples from synthesized fake samples. [Notes 11](11-gans-and-dcgans.md)

**ELBO (Evidence Lower Bound)** — The objective a VAE maximizes during training. ELBO = Expected log-likelihood of reconstruction − KL divergence. VAE loss = −ELBO. [Notes 09](09-autoencoders-and-vaes.md)

**Encoder** — The part of a network that maps raw input data into a compact latent representation (or distribution parameters μ and σ in a VAE). [Notes 09](09-autoencoders-and-vaes.md), [Notes 12](12-gan-architectures-and-image-translation.md)

**Forward diffusion** — A fixed mathematical process that systematically degrades an input image into isotropic Gaussian noise over a series of timesteps. [Notes 13](13-diffusion-models-and-ddpm.md)

**Generator** — The neural network in a GAN that learns to synthesize realistic data from a random noise vector to deceive the Discriminator. [Notes 11](11-gans-and-dcgans.md)

**KL divergence (Kullback-Leibler divergence)** — A measure of how different one probability distribution is from another. In VAEs, it regularizes the latent space by keeping learned distributions close to N(0, I). [Notes 09](09-autoencoders-and-vaes.md)

**Latent space** — The compressed, lower-dimensional space where models (Autoencoders, VAEs, GANs, LDMs) store learned feature representations. [Notes 09](09-autoencoders-and-vaes.md), [Notes 11](11-gans-and-dcgans.md)

**Likelihood** — The probability of observing data given a particular model and parameters. Distinct from probability in that the data is fixed and model parameters vary. [Notes 04](04-probability-fundamentals-and-llm-settings.md)

**LSTM (Long Short-Term Memory)** — A type of RNN with gated memory cells that can learn to remember or forget information over long sequences. [Notes 06](06-lstm-and-sequence-models.md)

**Masked convolution** — A convolution where the kernel is masked so a pixel can only depend on previously generated pixels, enabling autoregressive image generation. [Notes 08](08-transformer-types-and-image-generation.md)

**Minimax objective** — The zero-sum game formulation where the Discriminator maximizes its ability to identify real vs fake samples while the Generator minimizes the Discriminator's success. [Notes 11](11-gans-and-dcgans.md)

**Mode collapse** — A failure mode in GAN training where the Generator produces only a limited variety of outputs, failing to capture dataset diversity. [Notes 11](11-gans-and-dcgans.md)

**Multimodal AI** — Models natively built to understand, interleave, and generate multiple modalities (text, images, audio, video) in a unified shared embedding space. [Notes 14](14-llms-prompt-tuning-and-multimodal-ai.md)

**PEFT (Parameter-Efficient Fine-Tuning)** — Techniques that adapt foundation models to specialized tasks by updating only a tiny fraction of parameters while keeping the base model frozen. [Notes 14](14-llms-prompt-tuning-and-multimodal-ai.md)

**Pix2Pix** — A conditional GAN architecture for supervised image-to-image translation using paired datasets and a U-Net Generator with skip connections. [Notes 12](12-gan-architectures-and-image-translation.md)

**Posterior** — The updated probability of a hypothesis after observing data. In Bayesian terms: P(hypothesis | data). [Notes 04](04-probability-fundamentals-and-llm-settings.md)

**Prior** — The initial probability of a hypothesis before observing any data. In Bayesian terms: P(hypothesis). [Notes 04](04-probability-fundamentals-and-llm-settings.md)

**Prompt tuning** — A PEFT technique where trainable continuous soft prompt embeddings are prepended to the input sequence while the base LLM weights remain completely frozen. [Notes 14](14-llms-prompt-tuning-and-multimodal-ai.md)

**Reparameterization** — A trick used in VAEs to enable gradient flow through a sampling step. Instead of sampling z directly, sample ε ~ N(0,1) and compute z = μ + σ·ε. [Notes 09](09-autoencoders-and-vaes.md)

**Reverse diffusion** — The learned generative phase of a diffusion model where a neural network denoises data step by step to synthesize clean samples from pure Gaussian noise. [Notes 13](13-diffusion-models-and-ddpm.md)

**Self-supervised learning** — A learning paradigm where labels are automatically derived from the input data itself (e.g. predicting the next word in a sentence). [Notes 03](03-generative-ai-and-machine-learning.md)

**StyleGAN** — An advanced GAN architecture using a latent mapping network and style modulation to generate controllable, photorealistic images. [Notes 12](12-gan-architectures-and-image-translation.md)

**Temperature** — A parameter that controls the randomness of a language model's output distribution. Low temperature → more deterministic; high temperature → more random. [Notes 04](04-probability-fundamentals-and-llm-settings.md)

**Top-P (nucleus sampling)** — A sampling strategy where the model selects from the smallest set of tokens whose cumulative probability exceeds P. Controls output diversity. [Notes 04](04-probability-fundamentals-and-llm-settings.md)

**Transposed convolution** — A learned upsampling operation that increases the spatial resolution of feature maps in generator networks. [Notes 11](11-gans-and-dcgans.md)

**U-Net** — An encoder-decoder architecture with skip connections that preserve fine spatial details, widely used in Pix2Pix and DDPM denoisers. [Notes 12](12-gan-architectures-and-image-translation.md), [Notes 13](13-diffusion-models-and-ddpm.md)

**Wasserstein GAN (WGAN)** — A GAN architecture that uses the Wasserstein (Earth Mover's) distance to stabilize training and resolve vanishing gradients. [Notes 12](12-gan-architectures-and-image-translation.md)

---
*Generated from notes 01–14. Update when new notes are added.*
