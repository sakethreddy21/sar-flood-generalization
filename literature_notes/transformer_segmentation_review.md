# Literature Review: Vision Transformers & Hybrid Architectures for Remote Sensing Segmentation

**Key Papers:**
1. *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation* (Chen et al., 2021 - [arXiv:2102.04306](https://arxiv.org/abs/2102.04306))
2. *TransFuse: Fusing Transformers and CNNs for Medical Image Segmentation* (Zhang et al., 2021 - [arXiv:2102.08005](https://arxiv.org/abs/2102.08005))
3. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers* (Xie et al., 2021 - NeurIPS 2021)

---

## 1. Why Pure CNNs Fall Short for Remote Sensing & SAR

| Property | Convolutional Neural Networks (CNNs) | Vision Transformers (ViTs) | Hybrid Models (`TransUNet`) |
| :--- | :--- | :--- | :--- |
| **Receptive Field** | Local ($3\times 3$ or $5\times 5$ window), expands only via deep stacking. | Global from layer 1 ($O(N^2)$ pairwise attention between all patches). | High-res local CNN features + global ViT bottleneck. |
| **Inductive Bias** | Strong translation invariance and locality (great for low sample counts). | Weak inductive bias; learns relations purely from data. | Combines CNN inductive bias with Transformer global modeling. |
| **SAR Speckle Handling**| Convolutions act as adaptive spatial speckle filters. | Pure ViT tokenization can be sensitive to pixel-level speckle noise. | CNN lower layers filter speckle before tokenization. |
| **Hydrological Topology** | Struggles with long, narrow, fragmented river networks. | Models global connectivity across distant river basins. | Reconstructs fine boundaries with skip connections. |

---

## 2. TransUNet Mathematical Formulation

1. **CNN Feature Extraction:**  
   Given input SAR tensor $\mathbf{X} \in \mathbb{R}^{B \times 2 \times H \times W}$, a 4-stage convolutional backbone produces downsampled feature maps:
   $$\mathbf{F}_{\text{CNN}} \in \mathbb{R}^{B \times C \times \frac{H}{16} \times \frac{W}{16}} \quad (\text{e.g., } 32\times 32 \times 512)$$

2. **Patch Tokenization & Linear Embedding:**  
   $\mathbf{F}_{\text{CNN}}$ is flattened into a sequence of $N = \frac{H}{16} \times \frac{W}{16} = 1024$ spatial tokens, projected to dimension $d_{\text{model}}$:
   $$\mathbf{z}_0 = [\mathbf{x}_1 \mathbf{E}; \mathbf{x}_2 \mathbf{E}; \dots; \mathbf{x}_N \mathbf{E}] + \mathbf{E}_{\text{pos}}, \quad \mathbf{E} \in \mathbb{R}^{C \times d_{\text{model}}}, \mathbf{E}_{\text{pos}} \in \mathbb{R}^{N \times d_{\text{model}}}$$

3. **Multi-Head Self-Attention (MSA):**  
   Each Transformer encoder layer applies:
   $$\mathbf{z}'_\ell = \text{MSA}(\text{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}$$
   $$\mathbf{z}_\ell = \text{MLP}(\text{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell$$
   $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$

4. **Cascaded Upsampling Decoder (CUP):**  
   The contextualized tokens are reshaped back to $\mathbb{R}^{B \times d_{\text{model}} \times 32 \times 32}$, progressively upsampled, and concatenated with CNN skip features $\mathbf{E}_4, \mathbf{E}_3, \mathbf{E}_2, \mathbf{E}_1$ to yield full $512\times 512$ flood logits.

---

## 3. Anticipated Research Hypotheses for SAR Flood Segmentation

1. **Hypothesis 1 (Topological Continuity):** `TransUNet` will improve recall on narrow, fragmented drainage channels (the dominant in-domain failure mode in Sen1Floods11) by propagating global river connectivity through self-attention.
2. **Hypothesis 2 (False Alarm Suppression):** In zero-shot domain transfer, global contextual tokens will help the model disambiguate dry specular terrain (which is surrounded by arid topography) from genuine floodplains (which are hydrologically situated in river basins).
