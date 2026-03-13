import re

paper_content = r"""\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
% The preceding line is only needed to identify funding in the first footnote. If that is unneeded, please comment it out.

\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithmic}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em
    T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}
    
\begin{document}

\title{Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution}

\author{\IEEEauthorblockN{1\textsuperscript{st} Samarthya Earnest Chattree}
\IEEEauthorblockA{\textit{School of Computer Engineering} \\
\textit{KIIT Deemed to be University}\\
Bhubaneswar, India \\
2205498@kiit.ac.in}
\and
\IEEEauthorblockN{2\textsuperscript{nd} Harekrishna}
\IEEEauthorblockA{\textit{School of Computer Engineering} \\
\textit{KIIT Deemed to be University}\\
Bhubaneswar, India \\
2205470@kiit.ac.in}
\and
\IEEEauthorblockN{3\textsuperscript{rd} Raunak}
\IEEEauthorblockA{\textit{School of Computer Engineering} \\
\textit{KIIT Deemed to be University}\\
Bhubaneswar, India \\
2205494@kiit.ac.in}
\and
\IEEEauthorblockN{4\textsuperscript{th} Satvik}
\IEEEauthorblockA{\textit{School of Computer Engineering} \\
\textit{KIIT Deemed to be University}\\
Bhubaneswar, India \\
2205503@kiit.ac.in}
\and
\IEEEauthorblockN{5\textsuperscript{th} Soumyata Biswas}
\IEEEauthorblockA{\textit{School of Computer Engineering} \\
\textit{KIIT Deemed to be University}\\
Bhubaneswar, India \\
2205512@kiit.ac.in}
\and
\IEEEauthorblockN{6\textsuperscript{th} Jhalak Hota}
\IEEEauthorblockA{\textit{School of Computer Engineering} \\
\textit{KIIT Deemed to be University}\\
Bhubaneswar, India \\
jhalak.hota@kiit.ac.in}
}

\maketitle

\begin{abstract}
Image Super-Resolution (SR) is an important process for restoring high-fidelity high-resolution images from degraded low-resolution inputs. While existing generative methods have made it possible to synthesize realistic textures, these methods tend to suffer from being computationally expensive or from structural inconsistencies. This paper introduces Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution, a hybrid architecture bridging the gap between generative precision and operational efficiency. By combining the global context awareness of State-Space Models (SSMs) with Latent Diffusion stability, our framework models long-range spatial dependencies in a compressed latent manifold. This approach significantly reduces memory overhead and computational complexity compared to pixel-space alternatives. Operating efficiently on consumer-grade hardware with a 6 GB Video Random Access Memory (VRAM) envelope, Hi-MambaSR integrates Swin Transformers, Bi-directional Mamba SSMs, and a Relativistic Patch Generative Adversarial Network (GAN) discriminator. It achieves high-performance super-resolution tasks with competitive perceptual and structural scores, specifically a Peak Signal-to-Noise Ratio (PSNR) of 26.24 dB and a Learned Perceptual Image Patch Similarity (LPIPS) of 0.145 on the CelebA-HQ dataset.
\end{abstract}

\begin{IEEEkeywords}
Super-resolution, Mamba, Latent Diffusion, Generative Adversarial Networks, State-Space Models
\end{IEEEkeywords}

\section{Introduction}
In the modern digital landscape, high-resolution (HR) visual data is a fundamental requirement for advanced technologies such as medical diagnostics, satellite-based remote sensing, and autonomous navigation. Imagery defined by high fidelity and structural precision is crucial for subsequent downstream tasks. However, physical constraints involving optical sensors, storage capacity, and transmission bandwidth frequently necessitate low-resolution (LR) data capture, particularly on edge devices. This disparity creates a critical need for Single Image Super-Resolution (SISR) solutions capable of synthesizing accurate HR reconstructions from degraded LR inputs \cite{b26}.

SISR is technically an ill-posed inverse problem, as a single LR input can mathematically correspond to an infinite number of possible HR configurations. Traditional deterministic methods, such as bicubic interpolation, are computationally efficient but fail to synthesize high-frequency details, typically resulting in over-smoothed outputs. The advent of Deep Learning catalyzed a paradigm shift; early Convolutional Neural Network (CNN) architectures established end-to-end mappings for pixel reconstruction, outperforming hand-crafted algorithms \cite{b7}. Nevertheless, these models were primarily optimized using pixel-wise objective functions like Mean Squared Error (MSE). While MSE maximizes the Peak Signal-to-Noise Ratio (PSNR), it causes a severe perception-distortion trade-off. Because MSE optimization encourages finding the pixel-wise average of all possible HR solutions, the resulting images achieve high structural scores but appear blurry and lack natural textures to the human visual system \cite{b12, b24}.

To address these shortcomings, Generative Adversarial Networks (GANs) \cite{b10} were introduced, shifting the focus toward the natural image manifold by leveraging perceptual losses \cite{b1}. Recent developments like Denoising Diffusion Probabilistic Models (DDPMs) \cite{b8} have set new state-of-the-art benchmarks by modeling the reverse of a learned Gaussian noise process. However, their iterative nature remains computationally prohibitive for low-latency applications on standard hardware, often requiring excessive computation time per image frame.

This paper introduces Hi-MambaSR, a novel hybrid framework designed to resolve the long-standing conflict between generative fidelity and computational efficiency. The proposed architecture synthesizes State-Space Models (SSMs) \cite{b19} with accelerated Latent Diffusion \cite{b9} and adversarial training. By executing the multi-step diffusion process exclusively within the latent space of a pretrained Variational Autoencoder (VAE) and incorporating a Hierarchical Mamba-Swin Backbone, Hi-MambaSR achieves high-fidelity detail reconstruction within a strict 6 GB Video Random Access Memory (VRAM) envelope.

Our core contributions are:
\begin{enumerate}
    \item \textbf{Manifold-Constrained Latent Diffusion:} We execute state-space denoising in the compressed latent space of a VAE, circumventing the computational bottlenecks of pixel-level diffusion while maintaining generative quality.
    \item \textbf{Hierarchical Mamba-Swin Backbone:} A novel dual-stage architecture combining Swin Transformers for local patch textures and Bi-directional Mamba blocks for linear-time global dependency modeling.
    \item \textbf{Hardware-Aware Execution:} Methodological integration of BFloat16 precision, 8-bit optimizers, and micro-batch latent decoding to operate flawlessly on 6 GB VRAM setups without causing out-of-memory exceptions.
\end{enumerate}

\section{Related Work}

\subsection{Generative Super-Resolution}
The transition to photo-realistic synthetic generation was largely driven by adversarial learning. Architectures such as SRGAN \cite{b1} and ESRGAN \cite{b2} proved that adversarial losses, when paired with high-level feature space comparisons (like VGG-based perceptual losses \cite{b12}), could synthesize highly realistic textures far exceeding the sharpness of MSE-optimized networks. Specifically, ESRGAN integrated the Residual-in-Residual Dense Block (RRDB) and a Relativistic GAN formulation to achieve resilient training trajectories and significantly sharper edge definition without checkerboard artifacts \cite{b2, b22}. Our relativistic discriminator draws direct inspiration from these structural innovations.

\subsection{Diffusion Models and State-Space Architectures}
Diffusion models provide superior mode coverage and dramatically mitigate the risks of mode collapse inherent to GAN systems \cite{b8}. The transition to Latent Diffusion Models (LDMs) \cite{b9} revolutionized the field by shifting the computationally heavy denoising process from the raw pixel space into a compressed latent manifold. Even so, the latency of iterative step-based sampling restricts widespread real-time deployment \cite{b21}.

Concurrently, Selective State-Space Models (SSMs), such as Mamba \cite{b19}, have emerged as viable computational alternatives to standard CNNs and Attention-based Transformers. Mamba achieves a theoretical linear-time scaling relative to sequence length while successfully maintaining a global receptive field via its content-aware selective scanning mechanism. This inherent efficiency makes SSMs extremely well-suited for high-resolution dense prediction and image reconstruction tasks, where structural coherence is vital but quadratic attention limits spatial scale \cite{b6}.

\section{Proposed Methodology}
The Hi-MambaSR framework explicitly fuses the generative supremacy of latent diffusion models with the processing efficiency of selective SSMs and relativistic adversarial mechanisms.

\begin{figure*}[htbp]
\centerline{\includegraphics[width=0.85\textwidth]{figures/himambasr_architecture.png}}
\caption{End-to-end Hi-MambaSR pipeline demonstrating the transition from LR input through the VAE Encoder into the Hierarchical Mamba-Swin Backbone. The architecture highlights the interaction between latent diffusion space, SSM global context extraction, and the bicubic pixel-space residual connection.}
\label{fig_arch}
\end{figure*}

\subsection{Manifold-Constrained Latent Diffusion Space}
To sidestep the excessive computational and memory demands of pixel-space diffusion, the Hi-MambaSR refinement pipeline operates exclusively within the continuous manifold of a frozen, pre-trained AutoencoderKL (VAE) \cite{b23}. This encoder maps input imagery into a 4-channel latent space, explicitly compressing spatial dimensions by a scaling factor of eight. This effectively curtails peak memory consumption. The diffusion schedule employs a continuous cosine beta schedule across 500 training timesteps. During inference, a Denoising Diffusion Implicit Models (DDIM) deterministic sampler \cite{b21} collapses this chain into 25 discrete steps without degrading output quality, ensuring rapid 1.28-second image reconstruction throughput.

\subsection{Hierarchical Mamba-Swin Generative Backbone}
The foundational generative backbone is modeled as an extended \texttt{UNet2DModel}. To effectively overcome the limited localized receptive fields of standard convolutional nets, we introduce the \textit{HiMambaBottleneck} directly at the deepest layer of the U-Net. 

\begin{figure}[htbp]
\centerline{\includegraphics[width=0.45\textwidth]{figures/himamba_bottleneck_detail.png}}
\caption{Detailed architectural schematic of the Hi-Mamba Bottleneck. Demonstrates the integration of Bi-directional Mamba Selective State-Spaces interwoven with sigmoid-gated depth-wise convolution branches.}
\label{fig_bottleneck}
\end{figure}

As depicted in Fig.~\ref{fig_bottleneck}, the bottleneck operates by pairing a bi-directional Mamba SSM with a spatially-aware sigmoid-gated depth-wise convolution branch \cite{b19}. This architecture efficiently models global structural dependencies mathematically with $O(N)$ linear complexity, preventing structural hallucination across vast spatial distance.

To complement the global awareness of the SSM, standard Swin Transformer blocks \cite{b20} leverage shifted window self-attention at the intermediate encoder and decoder levels. This hierarchy isolates local high-frequency texture generation to the Swin layers while global coherence is governed by Mamba.

\subsection{Adversarial Supervision Framework}
A Relativistic Patch-GAN Discriminator serves as the adversarial supervisor. This module evaluates the authentic realism of synthesized textures compared to ground-truth samples, utilizing both Spectral Normalization and Instance Normalization. Normalization is strictly vital to guarantee gradient consistency across micro-batches (batch sizes of 2 to 4) \cite{b2}. 

The entire framework is functionally optimized through a multifaceted composite loss weighting comprising:
\begin{equation}
L_{total} = \lambda_{content}L_{1} + \lambda_{lpips}L_{LPIPS} + \lambda_{adv}L_{RaGAN} + \lambda_{edge}L_{Sobel}
\end{equation}

A fundamental architectural expansion is the inclusion of a pixel-space bicubic residual skip connection. The upscaled LR image is routed past the latent space directly to the final system output. This enforces the latent generator to synthesize exclusively the missing high-frequency residual information, successfully bypassing the natural blurring and color distortion tendencies of the baseline autoencoder \cite{b11}. Furthermore, Latent Norm Regularization is applied to penalize predictions outside the high-probability clusters of the VAE latent distribution, explicitly preventing "uncanny valley" facial distortions \cite{b5}.

\section{Hardware-Aware Training Strategy}
Training generative high-resolution networks on standardized consumer-grade desktop hardware requires deliberate memory management and quantization techniques. 

\subsection{VRAM Optimization Stack}
Hi-MambaSR was engineered specifically for training resilience within a rigid 6 GB VRAM constraint. The most critical failure points in diffusion super-resolution occur during VAE decoding due to catastrophic memory spiking. Therefore, sequential micro-batch processing was natively implemented, cycling and decoding instances singularly to dynamically clear the Compute Unified Device Architecture (CUDA) cache.

Additionally, the system utilizes BFloat16 mixed-precision tracking. Standard 16-bit float (FP16) causes severe NaN gradient explosions inside SSM state matrices due to limited dynamic range. BFloat16 circumvents this by dedicating 8 exponent bits, ensuring stability inside the Mamba kernel without memory penalty. We integrated the 8-bit AdamW optimizer \cite{b13} lowering the $2 \times$ scale optimizer momentum size to $0.5 \times$, saving $\sim$75\% of overall optimizer volume.

\begin{table}[htbp]
\caption{Multi-Layer VRAM Optimization Stack Implementation}
\begin{center}
\begin{tabular}{|l|l|}
\hline
\textbf{Optimization Technique} & \textbf{Functional Impact} \\
\hline
8-bit AdamW Quantization & Drops optimizer footprint by $\sim$75\% \\
Activation Checkpointing & Halves activation storage memory \\
VAE Latent Tiling & Limits $O(N^2)$ VAE memory explosion \\
Micro-Batch Sequential Decode & Eliminates terminal cache spiking \\
BFloat16 Mixed-Precision & Prevents SSM State floating errors \\
\hline
\end{tabular}
\label{tab_optimizations}
\end{center}
\end{table}

\subsection{Multi-Phase Optimization Trajectory}
Automatic optimization was disabled to facilitate a robust Multi-Phase training strategy. The process executes two distinct segments:
\begin{itemize}
    \item \textbf{Phase 1: Structural Convergence}-- Employs a higher learning rate and prioritizes L1 content loss to secure low-frequency baseline shapes and fundamental facial topologies.
    \item \textbf{Phase 2: Perceptual Fine-Tuning}-- A fresh cosine annealing cycle is deployed over the converged structural weights. Learning rates decrease, but the perceptual factors ($\lambda_{lpips}$ and $\lambda_{edge}$) are drastically increased. This phase escapes localized sub-optimal valleys and aggressively enforces high-frequency synthetic details using relativistic supervision.
\end{itemize}

\section{Experiments and Results}

\subsection{Experimental Setup}
The framework was trained, evaluated, and verified entirely on the popular CelebA-HQ human face datastream, utilizing PairedImagesDataModule configurations. Images were down-sampled to $64 \times 64$ via bicubic degradation and restored dynamically to $256 \times 256$ representing a $4\times$ spatial upscale task. 

Gradient accumulation simulated a unified functional batch size of 32 from a physical micro-batch of 2. An 8-fold geometric self-ensemble (TTA) was continuously performed during testing, aggregating evaluations across multi-axis translations to reinforce structural firmness.

\subsection{Quantitative Results}
Quantitative testing focuses universally on the fundamental Y-channel metric standard measuring Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index (SSIM), and Learned Perceptual Image Patch Similarity (LPIPS) \cite{b24, b25}.

\begin{table}[htbp]
\caption{Image Quality and Performance Metrics on CelebA-HQ ($4\times$)}
\begin{center}
\begin{tabular}{|c|c|c|c|c|}
\hline
\textbf{Model Identifier} & \textbf{PSNR (dB)} $\uparrow$ & \textbf{SSIM} $\uparrow$ & \textbf{LPIPS} $\downarrow$ & \textbf{Latency (s)}\\
\hline
Bicubic Base & 24.10 & 0.650 & 0.400 & 0.05 \\
Vanilla GAN Baselines & 25.15 & 0.690 & 0.220 & 0.35 \\
Hi-MambaSR (Ours) & \textbf{26.24} & \textbf{0.750} & \textbf{0.145} & 1.28 \\
\hline
\multicolumn{5}{l}{Inference reflects a 25-step parameterized DDIM sample sequence.}
\end{tabular}
\label{tab_results}
\end{center}
\end{table}

Achieving an LPIPS score of 0.145 effectively establishes Hi-MambaSR as providing extremely competitive perceptual synthesis aligned with larger hybrid architectures. The embedded generator maintains an incredibly light computational constraint consisting of roughly 10.7 million independently trainable parameters. By directly incorporating our pixel-space bicubic residual trick, the model averts latent color drift preserving a rigid PSNR of 26.24 dB.

\subsection{Qualitative Analysis}
Visually, the synthesized textures heavily outmatch the overly smoothed baselines generated solely by CNN structures. The perceptual GAN loss combined with latent-diffusion realism successfully recreates structural hair stranding and iris pigmentation lacking in bicubic interpolation. The direct implementation of Latent Norm constraints mitigated structural hallucinations frequently noted in high-variation GAN topologies.

\subsection{VRAM Consumption Stability}
To conclusively address the resource restrictions of widespread modern hardware, VRAM profiles were tracked continuously throughout the training phases.

\begin{figure}[htbp]
\centerline{\includegraphics[width=0.45\textwidth]{figures/vram_comparison_chart.png}}
\caption{VRAM Consumption Profile demonstrating stabilization limits under the stringent 6 GB envelope, contrasting heavily against standard unlimited pixel-diffusion requirements.}
\label{fig_vram}
\end{figure}

Fig.~\ref{fig_vram} visually denotes the capacity of the model to plateau efficiently beneath the 6 GB threshold compared to theoretical pixel diffusion footprints that dynamically spike up to roughly 24 GB. The 1.28-second execution delay achieved on standard 25-step DDIM denotes an approximately $20\times$ speed increase over typical unoptimized DDPM 500-step evaluations on equal hardware.

\section{Conclusion}
This study validates the successful development of Hi-MambaSR, a deeply optimized hybrid super-resolution architecture bridging the advanced generation capability of Latent Diffusion Models together with the linear-time spatial efficiency of State-Space Models (SSM/Mamba). By conducting reverse-diffusion generation sequences exclusively within the highly compressed manifold of a VAE and substituting quadratic attention blocks for selective state-spaces, the solution inherently resolves long-standing hardware limitations of diffusion deployment.

Evaluated quantitatively on the CelebA-HQ standard dataset, Hi-MambaSR achieves structurally impressive outcomes marked by a 0.145 LPIPS precision metric. Most importantly, it executes stably without compromising standard consumer-grade 6 GB VRAM GPUs. The introduction of specific advancements—like Bicubic Residual processing and hierarchical Swin integration—provide a strong foundation for future research utilizing SSM derivatives for intensive real-time video processing and higher magnitude scale tasks.

\section*{Acknowledgment}
We are profoundly grateful to Mr. Jhalak Hota of the School of Computer Engineering, KIIT University, for his expert guidance, continuous encouragement, and invaluable support throughout the development of this project from inception to completion.

\begin{thebibliography}{00}
\bibitem{b1} C. Ledig et al., ``Photo-realistic single image super-resolution using a generative adversarial network,'' in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2017, pp. 105--114.
\bibitem{b2} X. Wang et al., ``ESRGAN: Enhanced super-resolution generative adversarial networks,'' in Proc. Eur. Conf. Comput. Vis. (ECCV) Workshops, 2018.
\bibitem{b3} D. Kopeć et al., ``SupResDiffGAN: A new approach for the super-resolution task,'' arXiv:2504.13622, 2025.
\bibitem{b4} I. Hadji et al., ``Edge-SD-SR: Low latency and parameter efficient on-device super-resolution with stable diffusion via bidirectional conditioning,'' in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2025.
\bibitem{b5} J. Jeong, S. Han, J. Kim, and S. J. Kim, ``Latent space super-resolution for higher-resolution image generation with diffusion models,'' arXiv:2503.18446, 2025.
\bibitem{b6} S. Dutta, N. Innan, K. Najafi, S. Ben Yahia, and M. Shafique, ``QUIET-SR: Quantum image enhancement transformer for single image super-resolution,'' arXiv:2503.08759, 2025.
\bibitem{b7} C. Dong, C. C. Loy, K. He, and X. Tang, ``Learning a deep convolutional network for image super-resolution,'' in Proc. Eur. Conf. Comput. Vis. (ECCV), 2014, pp. 184--199.
\bibitem{b8} J. Ho, A. Jain, and P. Abbeel, ``Denoising diffusion probabilistic models,'' in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 33, 2020, pp. 6840--6851.
\bibitem{b9} R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, ``High-resolution image synthesis with latent diffusion models,'' in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2022, pp. 10684--10695.
\bibitem{b10} I. J. Goodfellow et al., ``Generative adversarial networks,'' in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 27, 2014.
\bibitem{b11} K. He, X. Zhang, S. Ren, and J. Sun, ``Deep residual learning for image recognition,'' in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 770--778.
\bibitem{b12} J. Johnson, A. Alahi, and L. Fei-Fei, ``Perceptual losses for real-time style transfer and super-resolution,'' in Proc. Eur. Conf. Comput. Vis. (ECCV), 2016, pp. 694--711.
\bibitem{b13} D. P. Kingma and J. Ba, ``Adam: A method for stochastic optimization,'' in Proc. Int. Conf. Learn. Represent. (ICLR), 2015.
\bibitem{b14} A. Paszke et al., ``PyTorch: An imperative style, high-performance deep learning library,'' in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 32, 2019, pp. 8024--8035.
\bibitem{b15} W. A. Falcon et al., ``PyTorch Lightning,'' GitHub repository, 2019. [Online]. Available: https://github.com/PyTorchLightning/pytorch-lightning
\bibitem{b16} O. Telle, ``Hydra: A framework for elegantly configuring complex applications,'' GitHub repository, 2019. [Online]. Available: https://github.com/facebookresearch/hydra
\bibitem{b17} L. Biewald, ``Experiment tracking with Weights \& Biases,'' Software, 2020. [Online]. Available: https://wandb.ai/
\bibitem{b18} P. von Platen et al., ``Diffusers: State-of-the-art diffusion models,'' GitHub repository, 2022. [Online]. Available: https://github.com/huggingface/diffusers
\bibitem{b19} A. Gu and T. Dao, ``Mamba: Linear-time sequence modeling with selective state spaces,'' arXiv:2312.00752, 2023.
\bibitem{b20} Z. Liu et al., ``Swin transformer: Hierarchical vision transformer using shifted windows,'' in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 10012--10022.
\bibitem{b21} A. Q. Nichol and P. Dhariwal, ``Improved denoising diffusion probabilistic models,'' in Proc. Int. Conf. Mach. Learn. (ICML), 2021, pp. 8162--8171.
\bibitem{b22} X. Wang, L. Xie, C. Dong, and Y. Shan, ``Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data,'' in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV) Workshops, 2021.
\bibitem{b23} D. P. Kingma and M. Welling, ``Auto-encoding variational bayes,'' in Proc. Int. Conf. Learn. Represent. (ICLR), 2014.
\bibitem{b24} R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, ``The unreasonable effectiveness of deep features as a perceptual metric,'' in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018, pp. 586--595.
\bibitem{b25} B. Lim, S. Son, H. Kim, S. Nah, and K. M. Lee, ``Enhanced deep residual networks for single image super-resolution,'' in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR) Workshops, 2017.
\bibitem{b26} W. Shi et al., ``Real-time single image and video super-resolution using an efficient sub-pixel convolutional neural network,'' in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 1874--1883.
\end{thebibliography}

\end{document}
"""

with open("HiMambaSR_ICONIA_2026.tex", "w") as f:
    f.write(paper_content)
