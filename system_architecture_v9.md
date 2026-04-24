# System Architecture: V9.5 Adversarial IoT IDS

The V9.5 architecture is designed for "battle-hardened" intrusion detection, specifically optimized to survive adversarial environments and label noise. It consists of two primary pipelines: the **Adversarial Training Pipeline** and the **Real-time Production Engine**.

## 1. High-Level Architecture Diagram

```mermaid
graph TD
    subgraph "Data Acquisition"
        A[Live Network Traffic] --> B[Damped Window Engine]
        C[N-BaIoT Dataset CSVs] --> D[Feature Pruning]
    end

    subgraph "Preprocessing Pipeline"
        B & D --> E[Log1p Transformation]
        E --> F[Min-Max Scaler]
    end

    subgraph "Adversarial Training Pipeline (Off-line)"
        F --> G[Real Attack Samples]
        G --> H["WGAN-GP (Generator & Critic)"]
        H --> I[Synthetic Attack Samples]
        G & I --> J[Augmented Training Set]
        J --> K[Label Noise Injection 25%]
        K --> L["HGBC Training (Specialized Weights)"]
        L --> M[Trained V9 Model]
    end

    subgraph "Production Engine (Inference)"
        M --> N[Classification Engine]
        F --> N
        N --> O{Confidence > Threshold?}
        O -- Yes --> P[Alert Trigger / Dashboard]
        O -- No --> Q[Logged as Benign]
    end
```

## 2. Component Descriptions

### A. Damped Window Engine (DWE)
The DWE is used during live inference to compute incremental statistics (mean, variance, weight) from raw packet streams without storing the entire history. This allows for lightweight, real-time feature extraction.

### B. WGAN-GP (Adversarial Augmentation)
The **Wasserstein GAN with Gradient Penalty** is the core of the system's robustness. It generates high-fidelity synthetic attack samples that "fill the gaps" in the training data, ensuring the model can generalize to attack variants it hasn't seen before.

### C. Robust HGBC Ensemble
The **Histogram Gradient Boosting Classifier** is chosen for its efficiency with large tabular data.
- **Label Noise Tolerance**: The model is trained on 25% corrupted labels to ensure it relies on statistical patterns rather than exact (possibly forged) labels.
- **Staged Accuracy**: The model utilizes 35 iterations with 8 leaf nodes, providing a fast yet deep decision tree structure.

### D. Multi-Class Classification Logic
The system classifies traffic into 10 distinct categories (Macro-Merged):
- **Benign**: Safe traffic.
- **Gafgyt Variants**: Combo, Junk, Scan, Flood (Macro-merged TCP/UDP).
- **Mirai Variants**: Ack, Scan, Syn, UDP, UDP-Plain.

## 3. Data Flow
1. **Raw Input**: Packets or CSV rows enter the system.
2. **Normalization**: Features are compressed via `log1p` and scaled to `[0,1]`.
3. **Inference**: The HGBC model predicts class probabilities.
4. **Decision**: If the confidence score exceeds the threshold (0.85 for live, 0.20 for simulation) and the class is non-benign, an alert is raised.
