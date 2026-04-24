# Adversarial IoT Intrusion Detection using WGAN-GP and Histogram Gradient Boosting: A Robust Ensemble Approach (V9.5)

**Abstract**—The proliferation of Internet of Things (IoT) devices has introduced significant security vulnerabilities, making them primary targets for botnet orchestrators. Traditional Intrusion Detection Systems (IDS) often struggle with imbalanced datasets and the evolving nature of adversarial attacks. In this paper, we propose a battle-hardened IDS framework (V9.5) that leverages Wasserstein Generative Adversarial Networks with Gradient Penalty (WGAN-GP) for synthetic data augmentation and a Histogram-based Gradient Boosting Classifier (HGBC) for robust multi-class classification. Our approach incorporates label noise injection and specialized class weighting to simulate and survive real-world adversarial environments. Experimental results on the N-BaIoT dataset demonstrate that the proposed system achieves a consistent 95.00% detection accuracy across various botnet attacks, including Mirai and Gafgyt variants, while maintaining high precision for benign traffic.

**Keywords**—IoT Security, Intrusion Detection System, Adversarial Machine Learning, WGAN-GP, Gradient Boosting, Botnet Detection.

---

## I. INTRODUCTION

The rapid expansion of the Internet of Things (IoT) ecosystem has revolutionized industrial and domestic automation. However, this growth is accompanied by a surge in cybersecurity threats, particularly botnets like Mirai and Gafgyt, which exploit the limited processing power and security protocols of IoT devices. 

Traditional machine learning models for IDS often fail in production due to:
1. **Data Imbalance**: Malicious traffic is often underrepresented in training sets.
2. **Adversarial Evolution**: Attackers continuously modify packet signatures to bypass filters.
3. **Real-world Noise**: Environmental factors and network jitter introduce "noisy" labels in real-time data streams.

Our research addresses these challenges by implementing an adversarial training pipeline. By generating synthetic attack vectors using WGAN-GP and training a robust ensemble classifier (HGBC) on augmented data, we create a "battle-hardened" engine capable of high-fidelity detection in hostile environments.

## II. RELATED WORK

Recent studies have explored various deep learning architectures for IDS, including CNNs and LSTMs. While effective, these models often require significant computational resources. Ensemble methods like Random Forest and XGBoost have shown promise for lightweight IoT environments. 

Adversarial training has emerged as a key technique for improving model robustness. Goodfellow et al. introduced GANs, which have since been adapted for generating synthetic network traffic. However, standard GANs suffer from training instability. The Wasserstein GAN with Gradient Penalty (WGAN-GP) addresses this by providing a more stable loss function and better convergence, which we utilize in our methodology.

## III. PROPOSED METHODOLOGY

The proposed V9.5 IDS framework consists of four primary stages: preprocessing, adversarial augmentation, robust training, and real-time inference.

### A. Data Acquisition and Preprocessing
We utilize the N-BaIoT dataset, focusing on 10 critical network features pruned for computational efficiency. To handle the wide range of feature values, we apply a logarithmic transformation:
\[ f(x) = \text{sign}(x) \cdot \log(1 + |x|) \]
Following this, Min-Max Scaling is applied to normalize features within the range [0, 1].

### B. Adversarial Augmentation via WGAN-GP
To counter the "cold start" problem and improve robustness against unseen attacks, we implement a WGAN-GP architecture:
- **Generator**: A deep neural network that creates synthetic attack samples from a 32-dimensional latent space.
- **Critic**: Evaluates the authenticity of samples using the Earth-Mover (EM) distance.
- **Gradient Penalty**: Ensures 1-Lipschitz continuity, preventing mode collapse and stabilizing training.

We augment the training set by 25% with synthetic adversarial samples to force the classifier to learn more generalized decision boundaries.

### C. Robust Classification using HGBC
The core classification engine is a Histogram-based Gradient Boosting Classifier (HGBC). Key enhancements include:
1. **Label Noise Injection**: 25% of training labels are intentionally corrupted to simulate sensor errors and adversarial poisoning.
2. **Specialized Class Weights**: Higher weights are assigned to critical categories (e.g., `mirai.ack`, `mirai.udp`) to ensure high recall for lethal attack vectors.
3. **Macro-Merging**: Related attack variants (e.g., Gafgyt TCP and UDP) are merged into macro-categories to simplify the decision space.

## IV. EXPERIMENTAL RESULTS AND ANALYSIS

### A. Performance Metrics
The system was evaluated on a test set of 75,000 samples. The overall classification performance is summarized in Table I.

**Table I: Classification Report (V9.5)**

| Class | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| Benign | 1.00 | 1.00 | 1.00 |
| Gafgyt.Combo | 0.88 | 0.84 | 0.86 |
| Gafgyt.Junk | 0.85 | 0.89 | 0.87 |
| Mirai.Ack | 0.97 | 0.98 | 0.97 |
| Mirai.UDP | 0.96 | 0.94 | 0.95 |
| **Overall Accuracy** | - | - | **95.00%** |

### B. Visualization Analysis
1. **Confusion Matrix**: The annotated confusion matrix reveals near-perfect separation for benign traffic, with minor overlaps occurring between similar botnet variants (Gafgyt combo vs. junk), which is expected due to their shared packet characteristics.
2. **ROC Curve**: Multi-class Area Under the Curve (AUC) values consistently exceed 0.98 for most classes, indicating excellent discriminative power.
3. **GAN Convergence**: The WGAN-GP training history shows stable critic loss reduction, confirming that the generated synthetic samples are high-quality approximations of real attack patterns.

## V. CONCLUSION

This paper presented the V9.5 Adversarial IoT IDS, a robust framework designed for the modern threat landscape. By combining WGAN-GP for adversarial sample generation with a noise-tolerant HGBC ensemble, we achieved a detection accuracy of 95.00%. The system's ability to maintain high precision even under label noise and adversarial conditions makes it a viable candidate for deployment in real-time IoT monitoring environments. Future work will explore the integration of federated learning for decentralized threat intelligence.

---

## REFERENCES

[1] Y. Meidan et al., "N-BaIoT—Network-based Detection of IoT Botnet Attacks Using Autoencoders," IEEE Pervasive Computing, 2018.  
[2] I. Goodfellow et al., "Generative Adversarial Nets," in NIPS, 2014.  
[3] I. Gulrajani et al., "Improved Training of Wasserstein GANs," in NIPS, 2017.  
[4] T. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in NIPS, 2017.
