# Cluster Label Review (Phase 2.1)

*Review of all 20 baseline clusters (model `aceaae32ac14`). On 2026-11-12 four label corrections (C5, C10, C15, C18) were **applied** to `config/cluster_labels.json` after reading the titles and abstracts of the six closest and six randomly sampled papers of each. The original labels are kept in that file under `previous_labels`, with reasons under `change_log`. The other 16 labels are unchanged; `config/cluster_labels_proposed.json` holds longer descriptive alternatives for them that were not applied. Cluster membership did not change. All labels remain AI-drafted interpretations that need human review.*

## Labels changed

| ID | Original label | Current label | Evidence from titles and abstracts |
|---:|---|---|---|
| C5 | Face & activity recognition | Face & activity recognition, mixed | The closest papers are all face recognition. Sampled members include human action recognition from video, forklift activity recognition from sensor data and occupation classification from images. Two themes share the word "recognition". |
| C10 | AI & society: ethics, governance | AI & society: ethics, AI overviews | The closest papers include an essay on algorithmic bias and an ethics review, but also a primer for social scientists, "New Trends in Artificial Intelligence", a national development survey and AI in marketing research. A sampled member is a book chapter on AI hardware. The cluster is not exclusively about ethics or governance. |
| C15 | Generative models (GANs, diffusion) | GANs & image synthesis | The six closest abstracts are about generative adversarial networks or GAN-style image synthesis. One of six sampled members is about diffusion models, and only 26% of 2024-2025 papers that mention diffusion fall in this cluster. |
| C18 | Domain adaptation & transfer | Domain adaptation | The closest abstracts are all (unsupervised) domain adaptation or domain shift. Transfer learning in general is not the theme. |

## How each cluster was reviewed

- Top 10 centroid terms (`results/tables/cluster_top_terms.csv`).
- The 10 development-period papers closest to the centroid, and 8 papers drawn at random from the cluster with seed 7 (`cluster_review_papers.csv`). Titles and OpenAlex topics were read for every cluster. Abstracts were read for C5, C10, C15 and C18 only.
- OpenAlex primary-topic mix: share of the top topic, and how many topics are needed to cover half of the cluster.
- **Recurrence:** the Jaccard overlap between the cluster and its best counterpart in six alternative models (K = 15, K = 25, two other seeds, LSA-100, LSA-200). A low value means the theme may be real but the cluster is not a stable unit.
- Where the papers go at K = 25 (`cluster_flow.csv`).

Ratings: **high** = one clear theme that recurs in most alternative models; **medium** = clear theme, but mixed with a neighbour, defined by a method word, or not recurring as a separate cluster; **low** = no single theme.

## Summary

| Rating | Clusters | Share of papers |
|---|---|---:|
| high | C1, C3, C6, C7, C11, C12, C13, C14, C16 | 44.2% |
| medium | C2, C4, C8, C9, C10, C15, C17, C18, C19 | 33.2% |
| low | C0, C5 | 22.6% |

- **Overly broad or mixed:** C0 (catch-all, three hidden themes), C5 (two themes), C2 (broad vision), C9 (knowledge graphs and GNNs joined by the word "graph"), C10 (ethics mixed with general overviews).
- **Defined by a method word, not a problem:** C4 (neural networks), C8 (CNNs).
- **Coherent but not stable units:** C15, C17, C18, C19.

These groups must not be presented as unambiguous research areas.

## Review table

| ID | Current label | Share | Top topic (share) | Recurrence (median / min Jaccard) | Rating |
|---:|---|---:|---|---|---|
| C0 | General ML applications (mixed) | 17.9% | Data Mining and Machine Learning Applications (8%) | 0.33 / 0.27 | low |
| C1 | Language & speech processing, LMs | 13.5% | Topic Modeling (33%) | 0.58 / 0.43 | high |
| C2 | Semantic segmentation & image features | 8.4% | Advanced Neural Network Applications (21%) | 0.36 / 0.27 | medium |
| C3 | Robotics: control & HRI | 6.7% | Robot Manipulation and Learning (22%) | 0.88 / 0.45 | high |
| C4 | Neural network fundamentals | 5.0% | Advanced Neural Network Applications (25%) | 0.44 / 0.40 | medium |
| C5 | Face & activity recognition, mixed | 4.7% | Face recognition and analysis (30%) | 0.38 / 0.28 | low |
| C6 | Object detection & tracking | 5.2% | Advanced Neural Network Applications (64%) | 0.62 / 0.44 | high |
| C7 | 3D vision, pose estimation & SLAM | 4.3% | Robotics and Sensor-Based Localization (43%) | 0.77 / 0.24 | high |
| C8 | CNN image classification | 4.1% | Advanced Neural Network Applications (51%) | 0.32 / 0.27 | medium |
| C9 | Knowledge graphs, ontologies & GNNs | 3.8% | Advanced Graph Neural Networks (41%) | 0.64 / 0.63 | medium |
| C10 | AI & society: ethics, AI overviews | 5.3% | Ethics and Social Impacts of AI (40%) | 0.88 / 0.86 | medium |
| C11 | Sentiment analysis & social media | 3.6% | Sentiment Analysis and Opinion Mining (85%) | 0.91 / 0.88 | high |
| C12 | Reinforcement learning & agents | 3.4% | Reinforcement Learning in Robotics (81%) | 0.88 / 0.53 | high |
| C13 | Recommender systems | 3.1% | Recommender Systems and Techniques (97%) | 0.94 / 0.93 | high |
| C14 | Clustering algorithms & data mining | 2.3% | Advanced Clustering Algorithms Research (57%) | 0.90 / 0.16 | high |
| C15 | GANs & image synthesis | 2.2% | Generative Adversarial Networks and Image Synthesis (73%) | 0.20 / 0.05 | medium |
| C16 | Path & motion planning | 2.1% | Robotic Path Planning Algorithms (81%) | 0.70 / 0.31 | high |
| C17 | Adversarial attacks & robustness | 1.7% | Adversarial Robustness in Machine Learning (95%) | 0.31 / 0.10 | medium |
| C18 | Domain adaptation | 1.3% | Domain Adaptation and Few-Shot Learning (67%) | 0.17 / 0.11 | medium |
| C19 | Anomaly & outlier detection | 1.4% | Anomaly Detection Techniques and Applications (87%) | 0.08 / 0.04 | medium |

## Evidence per cluster

### C0: General ML applications (mixed)

- **Longer descriptive alternative (not applied):** Mixed applied ML, data mining & learning theory (catch-all)
- **Top 10 terms:** data; learning; machine; machine learning; classification; model; algorithm; models; algorithms; analysis
- **Topic alignment:** top topic 8%, top three 18%; 12 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.139.
- **Closest papers:** `W2954936648` Effectiveness analysis of machine learning classification models for predicting personalized context-aware smartphone usage; `W4386883444` Classifying YouTube Videos Based on Their Quality: A Comparative Study of Seven Machine Learning Algorithms; `W4389544777` Machine Learning based Gender Prediction by Exploring Diverse Audio Features
- **Problems:** No dominant topic (largest 8%; 12 topics needed to cover half). Lowest cohesion (0.139). Closest papers are generic 'machine learning classification' studies; random members range from Naive Bayes sales prediction to convex-set learning theory.
- **Notes:** Honest generic label kept. At K=25 its papers split into applied ML/classification (28%), optimisation/statistical learning (23%) and knowledge/logic/information systems (30%), so it hides at least three themes.
- **Rating:** low. Human review still required: yes.

### C1: Language & speech processing, LMs

- **Longer descriptive alternative (not applied):** Natural language & speech processing (incl. language models)
- **Top 10 terms:** language; text; speech; models; model; word; task; natural language; natural; translation
- **Topic alignment:** top topic 33%, top three 65%; 2 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.182.
- **Closest papers:** `W4294133266` From Word Embeddings to Pre-Trained Language Models: A State-of-the-Art Walkthrough; `W4292199287` A pre-trained BERT for Korean medical natural language processing; `W4319591946` A Comprehensive Comparison of Pre-training Language Models
- **Problems:** Broad: at K=25 it separates into NLP/language models (65%), speech recognition (15%) and machine translation (9%). OpenAlex's top label 'Topic Modeling' (33%) is a misleading topic name for general NLP.
- **Notes:** Members are consistently NLP/speech. 'LMs' spelled out; in 2024-2025 66% of papers mentioning LLMs land here.
- **Rating:** high. Human review still required: yes.

### C2: Semantic segmentation & image features

- **Longer descriptive alternative (not applied):** Image feature learning: segmentation, attention & retrieval
- **Top 10 terms:** image; learning; semantic; feature; attention; features; segmentation; network; visual; images
- **Topic alignment:** top topic 21%, top three 45%; 4 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.195.
- **Closest papers:** `W4380303571` Deep Semantic-Aware Proxy Hashing for Multi-Label Cross-Modal Retrieval; `W4291653109` Deep Object Co-Segmentation and Co-Saliency Detection via High-Order Spatial-Semantic Network Modulation; `W3192829953` MGSeg: Multiple Granularity-Based Real-Time Semantic Segmentation Network
- **Problems:** Broad vision cluster; boundaries move between models (best-match Jaccard 0.27-0.50). Includes detection and tracking papers that could sit in C6.
- **Notes:** Closest papers are semantic segmentation and cross-modal retrieval; random members include knowledge distillation and remote sensing.
- **Rating:** medium. Human review still required: yes.

### C3: Robotics: control & HRI

- **Longer descriptive alternative (not applied):** Robotics: control, design & human-robot interaction
- **Top 10 terms:** robot; robots; control; human; robotic; mobile; motion; interaction; design; human robot
- **Topic alignment:** top topic 22%, top three 56%; 3 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.199.
- **Closest papers:** `W2909019673` Motion Control and Velocity-Based Dynamic Compensation for Mobile Robots; `W4388909739` Adaptive Admittance Control for Safety-Critical Physical Human Robot Collaboration; `W4315629426` At Least, Be Human: Humanizing the Robot as a Medium for Communication
- **Problems:** Spans mobile-robot control, manipulation and social HRI.
- **Notes:** Consistent robotics content; reproduced in most models (Jaccard 0.86-0.90, except K=15).
- **Rating:** high. Human review still required: yes.

### C4: Neural network fundamentals

- **Longer descriptive alternative (not applied):** Neural networks: architectures, training & compression (method-defined)
- **Top 10 terms:** neural; networks; neural networks; network; neural network; deep; deep neural; training; learning; model
- **Topic alignment:** top topic 25%, top three 59%; 2 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.210.
- **Closest papers:** `W4386896055` Critical Review of Neural Network Generations and Models Design; `W4362719847` A Short Overview of the Main Concepts of Artificial Neural Networks; `W3023402059` ExpDNN: Explainable Deep Neural Network
- **Problems:** Defined by method vocabulary, not a research problem. Overlaps C8; at K=25 72% of it merges with CNN papers.
- **Notes:** Closest papers are overviews of neural networks, activation functions, quantisation and pruning.
- **Rating:** medium. Human review still required: yes.

### C5: Face & activity recognition, mixed

- **Original label (replaced 2026-11-12):** Face & activity recognition
- **Longer descriptive alternative (not applied):** Face recognition & human activity recognition (two themes)
- **Top 10 terms:** recognition; face; face recognition; facial; image; human; features; accuracy; images; video
- **Topic alignment:** top topic 30%, top three 54%; 3 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.208.
- **Closest papers:** `W4293093600` Ingenious Methodology to Detect Disguised Human Faces with Masks using Deep Neural Network; `W4353088285` Face Recognition with Deep Neural Network in Real-World Scenes; `W3191679913` Face Recognition Locker
- **Problems:** Two themes joined by the word 'recognition'. At K=25 it splits into face recognition (38%) and activity recognition (22%). Not reproduced in any other model (Jaccard 0.28-0.40).
- **Notes:** Label states both themes. Trend statements about this cluster are sensitive to the model.
- **Rating:** low. Human review still required: yes.

### C6: Object detection & tracking

- **Longer descriptive alternative (not applied):** Object detection & tracking
- **Top 10 terms:** detection; object; object detection; tracking; objects; target; network; accuracy; algorithm; model
- **Topic alignment:** top topic 64%, top three 88%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.233.
- **Closest papers:** `W3083386793` Object Detection from Images using Convolutional Neural Network based on Deep Learning; `W4224283975` Multi-scene small object detection with modified YOLOv4; `W4293198759` A Stable Lightweight and Adaptive Feature Enhanced Convolution Neural Network for Efficient Railway Transit Object Detection
- **Problems:** OpenAlex's top label is the generic 'Advanced Neural Network Applications' (64%).
- **Notes:** Closest and random papers are object detection (YOLO, small objects, remote sensing).
- **Rating:** high. Human review still required: yes.

### C7: 3D vision, pose estimation & SLAM

- **Longer descriptive alternative (not applied):** 3D vision, pose estimation & SLAM
- **Top 10 terms:** estimation; 3d; pose; camera; localization; slam; pose estimation; depth; lidar; mapping
- **Topic alignment:** top topic 43%, top three 77%; 2 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.216.
- **Closest papers:** `W4285260479` Robust Pose Estimation via Hybrid Point and Twin Line Reprojection for RGB-D Vision Navigation; `W2986250894` Robust Monocular Visual Odometry Trajectory Estimation in Urban Environments; `W3208394050` 3D Human Pose Estimation Using RGBD Camera
- **Problems:** One alternative seed did not reproduce it (Jaccard 0.24).
- **Notes:** Odometry, LiDAR calibration, 3D pose estimation.
- **Rating:** high. Human review still required: yes.

### C8: CNN image classification

- **Longer descriptive alternative (not applied):** Applied CNN image classification (method-defined)
- **Top 10 terms:** convolutional; cnn; convolutional neural; neural; network; neural network; image; classification; networks; recognition
- **Topic alignment:** top topic 51%, top three 65%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.238.
- **Closest papers:** `W4323313312` Theoretical Understanding of Convolutional Neural Network: Concepts, Architectures, Applications, Future Directions; `W3167144062` Image Character Recognition using Convolutional Neural Networks; `W3011374554` Deep Residual Neural Network for Age Classification with Face Image
- **Problems:** Defined by 'convolutional/CNN'. Applications are heterogeneous (handwriting, food, weather, age). Not reproduced in other models (Jaccard 0.27-0.36).
- **Notes:** Closest papers are CNN reviews and applied CNN classifiers.
- **Rating:** medium. Human review still required: yes.

### C9: Knowledge graphs, ontologies & GNNs

- **Longer descriptive alternative (not applied):** Graphs: knowledge graphs, ontologies & graph neural networks
- **Top 10 terms:** graph; knowledge; graphs; knowledge graph; ontology; node; information; semantic; data; nodes
- **Topic alignment:** top topic 41%, top three 77%; 2 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.224.
- **Closest papers:** `W4387929565` A Study on Knowledge Graph Embeddings and Graph Neural Networks for Web Of Things; `W4206227778` Design of Warning System Based on Knowledge Graph; `W2997777208` Knowledge Graph Embedding Based On Multi-information Fusion
- **Problems:** Joins symbolic knowledge representation (ontologies, 24%) with graph neural networks (41%) through the word 'graph'.
- **Notes:** Both sub-themes are visible in closest and random papers.
- **Rating:** medium. Human review still required: yes.

### C10: AI & society: ethics, AI overviews

- **Original label (replaced 2026-11-12):** AI & society: ethics, governance
- **Longer descriptive alternative (not applied):** AI in society: ethics, governance & general AI overviews
- **Top 10 terms:** ai; intelligence; artificial intelligence; artificial; intelligence ai; ethical; human; systems; research; technologies
- **Topic alignment:** top topic 40%, top three 70%; 2 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.260.
- **Closest papers:** `W4409113898` Artificial Intelligence and unintended bias: A call for responsible innovation; `W3161914018` Artificial intelligence(A.I.)in Social Sciences: A Primer; `W2992416843` Analysis of the Development Status of Artificial Intelligence Technology at Home and Abroad
- **Problems:** Mixes ethics/governance with general overviews, primers and application surveys about 'artificial intelligence'. Highest book-chapter share (14%). Reproduced in every alternative model (Jaccard 0.86-0.92).
- **Notes:** 'General AI overviews' added because several closest papers are surveys ('New Trends in Artificial Intelligence', 'AI in Space Exploration'), not ethics.
- **Rating:** medium. Human review still required: yes.

### C11: Sentiment analysis & social media

- **Longer descriptive alternative (not applied):** Sentiment analysis & social media
- **Top 10 terms:** sentiment; sentiment analysis; analysis; social; media; social media; twitter; tweets; opinion; negative
- **Topic alignment:** top topic 85%, top three 94%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.278.
- **Closest papers:** `W4383551044` A Review on Sentiment Analysis Methodologies, Practices and Applications with Machine Learning; `W4317039237` Sentiment Analysis for People’s Opinions about COVID-19 Using LSTM and CNN Models; `W2978652207` Microblog Sentiment Prediction based on User Past Content
- **Notes:** 85% one OpenAlex topic; reproduced in all models (0.87-0.92).
- **Rating:** high. Human review still required: yes.

### C12: Reinforcement learning & agents

- **Longer descriptive alternative (not applied):** Reinforcement learning & multi-agent control
- **Top 10 terms:** reinforcement learning; reinforcement; learning; policy; rl; agent; agents; reward; deep reinforcement; control
- **Topic alignment:** top topic 81%, top three 85%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.265.
- **Closest papers:** `W3110938968` Basics of Reinforcement Learning; `W3100191104` Scalable Reinforcement Learning Policies for Multi-Agent Control; `W3203999993` Nested Policy Reinforcement Learning.
- **Problems:** At K=25 splits into RL and multi-agent RL.
- **Notes:** 81% one topic; reproduced in K=20 models (0.87-0.91).
- **Rating:** high. Human review still required: yes.

### C13: Recommender systems

- **Longer descriptive alternative (not applied):** Recommender systems
- **Top 10 terms:** recommendation; user; users; recommender; recommendations; items; recommender systems; item; systems; collaborative
- **Topic alignment:** top topic 97%, top three 99%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.263.
- **Closest papers:** `W4393186329` Knowledge-aware Multi-view Cross Learning for Edge-based Collaborative Recommendation; `W4320887289` Improved collaborative filtering personalized recommendation algorithm based on k-means clustering and weighted similarity on the reduced item space; `W2914904117` Signed Distance-based Deep Memory Recommender
- **Notes:** 97% one topic; reproduced in all models (0.91-0.95).
- **Rating:** high. Human review still required: yes.

### C14: Clustering algorithms & data mining

- **Longer descriptive alternative (not applied):** Clustering algorithms & data-mining applications
- **Top 10 terms:** clustering; cluster; clusters; means; data; algorithm; clustering algorithm; algorithms; clustering algorithms; means clustering
- **Topic alignment:** top topic 57%, top three 81%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.256.
- **Closest papers:** `W7219297093` A MODIFIED K-MEANS CLUSTERING METHOD FOR EFFECTIVE UPDATING OF CLUSTER CENTROID; `W4287965205` Comparative Analysis of K-Means and Enhanced K-Means Algorithms for Clustering; `W3016128195` Comparative Study of K-Means Clustering Using Iris Data Set for Various Distances
- **Problems:** Merged into a larger cluster at K=15.
- **Notes:** K-means variants and applied clustering/data-mining studies; reproduced at K=20 and 25 (0.87-0.93).
- **Rating:** high. Human review still required: yes.

### C15: GANs & image synthesis

- **Original label (replaced 2026-11-12):** Generative models (GANs, diffusion)
- **Longer descriptive alternative (not applied):** Generative adversarial networks & image synthesis
- **Top 10 terms:** generative; adversarial; generative adversarial; gan; image; adversarial networks; images; gans; generation; adversarial network
- **Topic alignment:** top topic 73%, top three 79%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.250.
- **Closest papers:** `W4388827493` Face image generation and feature visualization using deep convolutional generative adversarial networks; `W2905596863` Non-Adversarial Image Synthesis With Generative Latent Nearest Neighbors; `W3030076027` Generative Adversarial Networks (GANs): An Overview of Theoretical Model, Evaluation Metrics, and Recent Developments
- **Problems:** Coherent (73% one topic) but not reproduced as a separate cluster in other models (Jaccard 0.05-0.30); it tends to merge with adversarial attacks through the word 'adversarial'. Only 26% of 2024-2025 papers mentioning diffusion land here.
- **Notes:** 'Diffusion' removed from the name: the cluster was defined by GAN vocabulary in 2019-2023.
- **Rating:** medium. Human review still required: yes.

### C16: Path & motion planning

- **Longer descriptive alternative (not applied):** Path & motion planning (robots, UAVs)
- **Top 10 terms:** planning; path; path planning; algorithm; robot; obstacles; environment; collision; robots; motion
- **Topic alignment:** top topic 81%, top three 90%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.308.
- **Closest papers:** `W4327956071` Review of Autonomous Path Planning Algorithms for Mobile Robots; `W3211246852` Overview of UAV path planning algorithms; `W3217309666` Decentralized Path Planning for Multi-Objective Robot Swarm System
- **Problems:** Two alternative models merge it with other robotics clusters.
- **Notes:** 81% one topic; UAV planning is prominent in 2024-2025.
- **Rating:** high. Human review still required: yes.

### C17: Adversarial attacks & robustness

- **Longer descriptive alternative (not applied):** Adversarial attacks & robustness
- **Top 10 terms:** adversarial; attacks; attack; adversarial attacks; adversarial examples; examples; perturbations; defense; robustness; adversarial training
- **Topic alignment:** top topic 95%, top three 97%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.306.
- **Closest papers:** `W3009360213` Towards Robust Ensemble Defense Against Adversarial Examples Attack; `W4319024421` A Robust Adversarial Example Attack Based on Video Augmentation; `W4206316065` Rotation Transformation: A Method to Improve the Transferability of Adversarial Examples
- **Problems:** Coherent (95% one topic), but in several alternative models it merges with GANs (Jaccard 0.10-0.60).
- **Notes:** Label unchanged.
- **Rating:** medium. Human review still required: yes.

### C18: Domain adaptation

- **Original label (replaced 2026-11-12):** Domain adaptation & transfer
- **Longer descriptive alternative (not applied):** Domain adaptation
- **Top 10 terms:** domain; adaptation; domain adaptation; source; target; target domain; domains; source domain; unsupervised domain; unsupervised
- **Topic alignment:** top topic 67%, top three 76%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.318.
- **Closest papers:** `W3206487064` Source Data-free Unsupervised Domain Adaptation for Semantic Segmentation; `W2964934387` Unifying Unsupervised Domain Adaptation and Zero-Shot Visual Recognition; `W4361852783` Guided Discrimination and Correlation Subspace Learning for Domain Adaptation
- **Problems:** Coherent (67% one topic) but small and not reproduced in other K=20 models (Jaccard 0.09-0.19); found again at K=25 (0.81).
- **Notes:** '& transfer' dropped: members are specifically (unsupervised) domain adaptation.
- **Rating:** medium. Human review still required: yes.

### C19: Anomaly & outlier detection

- **Longer descriptive alternative (not applied):** Anomaly & outlier detection
- **Top 10 terms:** anomaly; anomaly detection; detection; anomalies; data; outlier; abnormal; time series; anomalous; series
- **Topic alignment:** top topic 87%, top three 92%; 1 topic(s) cover half of the cluster. Mean cosine similarity to centroid 0.304.
- **Closest papers:** `W4312749883` Anomaly detection method applied to vehicle monitoring; `W4306726673` A procedure for anomaly detection and analysis; `W4389041079` Discriminative Learning for Supervised Anomaly Detection
- **Problems:** Coherent (87% one topic) but not reproduced as a separate cluster in any alternative model (Jaccard <= 0.12).
- **Notes:** Label unchanged; the cluster as a unit is specific to this model.
- **Rating:** medium. Human review still required: yes.

## How to change a label

Edit the text in `config/cluster_labels.json` (keep `model_fingerprint` unchanged; keep labels to about 34 characters so figures do not truncate them), then run:

```bash
python team/01_clustering/run_pipeline.py --mode full --stage final
python team/01_clustering/run_pipeline.py --mode full --stage figures
python team/01_clustering/run_advanced.py --stage analyze
```

Only the label text in `cluster_summary.csv` and the figure labels change; cluster assignments do not.
