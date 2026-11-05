# AI Definition Review

This review checks the 60-topic definition used for all datasets. **The definition has not been changed.** Issues and recommended changes are listed for the team to decide. Every number comes from OpenAlex on 2026-11-05 and is stored in `results/tables/`.

## Summary

The definition is consistent, focused and usable, and it applies the same rule to every year. Three issues need a team decision:

1. **Its reach falls over time for most areas,** so it is not equally representative of each year.
2. **The boundary around applied AI is uneven.** It excludes *AI in Healthcare* but includes the generic *Artificial Intelligence Applications*.
3. **A few included topics mention AI terms rarely,** so they may hold off-topic work.

## How to read the measures

- **Works 2019–2025:** works whose primary topic is this topic, under the project's type, language and retraction filters.
- **All years:** the topic's total in OpenAlex, with no filters.
- **AI terms:** the share of the topic's abstracts that use a phrase such as "machine learning" or "robot". This is a screening signal and does not measure relevance. Symbolic AI, for example, may be real AI research without using these phrases.
- **Reach:** the share of works matching an area's phrase that fall inside the definition. It compares definitions and years, and it is not recall, because phrases also match applied work that is out of scope by design.

Flags come from fixed thresholds: included topics under 35% AI terms, and excluded topics at 50% or more, for topics of at least 1,000 works. Written notes are a reviewer's judgment.

## Reach by year

The definition is one fixed list, so the rule is the same across years. The share of each area it captures is not.

![Reach of the definition by year](../results/figures/definition_reach_by_year.png)

| Area | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Machine Learning | 20% | 18% | 17% | 15% | 14% | 13% | 11% |
| Natural Language Processing | 59% | 56% | 56% | 53% | 52% | 48% | 42% |
| Large Language Models | 55% | 61% | 71% | 66% | 55% | 54% | 47% |
| Computer Vision | 50% | 49% | 49% | 48% | 46% | 45% | 40% |
| Robotics | 32% | 30% | 31% | 30% | 31% | 30% | 31% |
| AI Agents | 43% | 44% | 45% | 42% | 45% | 42% | 35% |

Works matching each phrase, across the same base population:

| Area | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Machine Learning | 49,898 | 67,353 | 87,436 | 104,167 | 133,007 | 176,740 | 236,509 |
| Natural Language Processing | 5,833 | 6,948 | 9,361 | 10,102 | 14,156 | 20,403 | 27,424 |
| Large Language Models | 20 | 46 | 134 | 583 | 8,640 | 32,733 | 67,630 |
| Computer Vision | 8,437 | 9,693 | 12,291 | 14,073 | 17,772 | 21,194 | 24,050 |
| Robotics | 41,215 | 44,213 | 47,518 | 50,204 | 56,941 | 67,430 | 80,642 |
| AI Agents | 698 | 730 | 865 | 841 | 1,131 | 1,860 | 5,295 |

**What this means.** Most areas spread into applied fields faster than the core topics grow, so a fixed list captures less of them each year. Robotics is the exception, flat at about 31%. A trend inside the dataset therefore describes the defined core of AI research, and may understate how fast an area spread into other fields. Very small early counts, such as 20 large language model matches in 2019, make those early shares unreliable.

## The six target areas

| Area | Reach, 2019 to 2025 | Largest destinations outside the definition | Coverage problem |
|---|---|---|---|
| Machine Learning | 20% to 11% | *AI in Healthcare* (3.8%), *Network Security and Intrusion Detection* (2.4%), *Smart Agriculture and AI* (2.1%) | The phrase is used as a tool across science, so low reach is expected. Core method papers are covered, but no list can reach all applied use. |
| Large Language Models | 55% to 47% | *AI in Healthcare and Education* (7.1%), *Software Engineering Research* (3.3%), *AI in Education* (2.7%) | Reach is highest for this area, but it depends heavily on *Topic Modeling*, which holds 18.4% of matches despite its name. It peaked at 71% in 2021, on only 134 works. |
| Natural Language Processing | 59% to 42% | *AI in Healthcare and Education* (2.8%), *Biomedical Text Mining and Ontologies* (2.2%), *AI in Education* (1.7%) | Well covered at the core, with reach falling as language models move into applied fields. |
| Computer Vision | 50% to 40% | *Smart Agriculture and AI* (5.4%), *Hand Gesture Recognition Systems* (2.2%), *Industrial Vision Systems and Defect Detection* (2.2%) | Excluding medical imaging removes much deep vision work, by design. *Advanced Neural Network Applications* alone holds 15.3% of matches. |
| Robotics | 32% to 31% | *Robotic Mechanisms and Dynamics* (3.8%), *Soft Robotics and Applications* (3.6%) | Stable but low. Some mechanical-robotics work is left out. |
| AI Agents | 43% to 35% | *AI in Service Interactions* (2.7%); the rest is widely scattered | **Weakest fit.** No OpenAlex topic is about modern AI agents, so matches scatter across many topics. *Multi-Agent Systems and Negotiation* has only 6,787 works, and just 28% of its abstracts use AI terms. Treat claims about AI agents with particular care. |

Percentages are shares of all works matching that area's phrase, 2019–2025.

## Other issues found

**The applied-AI boundary is uneven.** *Artificial Intelligence Applications* (T13904) is included and has 18,898 works, while *Artificial Intelligence in Healthcare* (T11396) and similar topics are outside. The existing rule, "the domain is the subject and AI is a tool", cannot separate these from their names alone.

**Five sizeable included topics mention AI terms rarely.** Under 25% of abstracts in these topics use them:

| Topic | AI terms | View |
|---|---:|---|
| *Bayesian Methods and Mixture Models* | 8% | Mostly statistics. The strongest candidate for removal. |
| *Advanced Clustering Algorithms Research* | 17% | Mixed, and clustering is used widely outside AI. |
| *Logic, Reasoning, and Knowledge* | 20% | Symbolic AI, which the phrases miss. Reasonable to keep. |
| *Semantic Web and Ontologies* | 20% | Knowledge representation. Reasonable to keep. |
| *Bayesian Modeling and Causal Inference* | 22% | Shared with statistics. Worth reading a sample. |

**Some excluded topics look like AI research.** *Privacy-Preserving Technologies in Data* (45,834 works) holds federated learning, and 46% of its abstracts use AI terms. *Digital Media Forensic Detection* (11,633 works) holds deepfake detection.

**Most excluded topics are correctly excluded.** Cryptography, quantum computing, geology and similar topics confirm the original reason for rejecting the plain subfield filter.

**The population itself moves.** It fell from 1,151,705 to 1,151,498 works in about four hours, because OpenAlex updates its index. Counts should always be reported with their date.

## Recommended changes

None of these has been applied.

| Priority | Recommendation | Reason |
|---|---|---|
| 1 | **Keep the definition fixed for this dataset version,** and report reach by year alongside any trend claim | All three members share this dataset, and consistency matters more than extra coverage at this stage |
| 2 | **Decide the applied-AI boundary as a team,** and either remove T13904 or state why it stays | It is the one clear inconsistency in the current rule |
| 3 | **Consider adding** *Robotic Mechanisms and Dynamics* (T10571) and *Soft Robotics and Applications* (T10868) | Robotics has the lowest reach among well-defined areas, and these are robotics by name |
| 4 | **Consider adding** *Privacy-Preserving Technologies in Data* (T10764) and *Digital Media Forensic Detection* (T12357) | They hold AI methods, though both also contain non-AI work |
| 5 | **Read 30 sampled papers from** *Bayesian Methods and Mixture Models* **and** *Advanced Clustering Algorithms Research*, then decide | A text proxy should not decide this alone |
| 6 | **Describe AI Agents narrowly in the report** | The taxonomy cannot isolate this area |

**Cost of changing later.** No recollection is needed. Removing a topic filters existing rows, and adding a topic means sampling that topic at the same yearly fractions and appending it as a new stage. The change would be a new dataset version, and it would change the definition fingerprint in the manifest.

## Decision table

All 122 reviewed topics. The same data is in `results/tables/ai_definition_review.csv`.

### Included: AI Ethics and Society (1 topics, 44,245 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10883 | Ethics and Social Impacts of AI | Include | Subject is the study of AI itself | 44,245 | 137,558 | 62% | Social-science studies of AI; methods differ from the technical areas |

### Included: Agents and Knowledge (5 topics, 48,473 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10215 | Semantic Web and Ontologies | Include | Subject is agents, planning, reasoning or knowledge representation | 16,655 | 139,214 | 20% | Only 20% of abstracts use AI terms: possible off-topic work; Knowledge engineering; large share predates or sits apart from machine learning |
| T11010 | Logic, Reasoning, and Knowledge | Include | Subject is agents, planning, reasoning or knowledge representation | 11,536 | 113,478 | 20% | Only 20% of abstracts use AI terms: possible off-topic work; Includes formal logic that is only loosely AI |
| T11574 | Artificial Intelligence in Games | Include | Subject is agents, planning, reasoning or knowledge representation | 7,541 | 46,714 | 50% | — |
| T10456 | Multi-Agent Systems and Negotiation | Include | Subject is agents, planning, reasoning or knowledge representation | 6,787 | 72,650 | 28% | Only 28% of abstracts use AI terms: possible off-topic work |
| T10906 | AI-based Problem Solving and Planning | Include | Subject is agents, planning, reasoning or knowledge representation | 5,954 | 60,051 | 49% | — |

### Included: Computer Vision (14 topics, 325,430 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10036 | Advanced Neural Network Applications | Include | Subject is machine perception of images or video | 117,583 | 205,059 | 65% | Name is generic: in practice mostly deep vision models |
| T10775 | Generative Adversarial Networks and Image Synthesis | Include | Subject is machine perception of images or video | 33,295 | 57,640 | 34% | Only 34% of abstracts use AI terms: possible off-topic work |
| T10331 | Video Surveillance and Tracking Methods | Include | Subject is machine perception of images or video | 30,553 | 114,692 | 42% | — |
| T10812 | Human Pose and Action Recognition | Include | Subject is machine perception of images or video | 23,451 | 47,230 | 52% | — |
| T10444 | Context-Aware Activity Recognition Systems | Include | Subject is machine perception of images or video | 21,286 | 74,929 | 54% | Includes wearable-sensor work beyond vision |
| T11448 | Face recognition and analysis | Include | Subject is machine perception of images or video | 20,841 | 66,144 | 57% | — |
| T10601 | Handwritten Text Recognition Techniques | Include | Subject is machine perception of images or video | 20,762 | 85,693 | 58% | — |
| T10531 | Advanced Vision and Imaging | Include | Subject is machine perception of images or video | 16,130 | 89,166 | 43% | — |
| T10627 | Advanced Image and Video Retrieval Techniques | Include | Subject is machine perception of images or video | 11,513 | 49,270 | 36% | — |
| T10824 | Image Retrieval and Classification Techniques | Include | Subject is machine perception of images or video | 9,331 | 78,346 | 40% | — |
| T10057 | Face and Expression Recognition | Include | Subject is machine perception of images or video | 8,047 | 44,690 | 31% | Only 31% of abstracts use AI terms: possible off-topic work |
| T11605 | Visual Attention and Saliency Detection | Include | Subject is machine perception of images or video | 5,975 | 20,119 | 34% | Only 34% of abstracts use AI terms: possible off-topic work |
| T11439 | Video Analysis and Summarization | Include | Subject is machine perception of images or video | 3,672 | 26,836 | 39% | — |
| T12549 | Image and Object Detection Techniques | Include | Subject is machine perception of images or video | 2,991 | 23,409 | 28% | Only 28% of abstracts use AI terms: possible off-topic work |

### Included: Machine Learning (20 topics, 317,314 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10203 | Recommender Systems and Techniques | Include | Subject is a machine learning method, theory or data-mining task | 45,771 | 117,429 | 38% | Sits in Information Systems and outside the six target areas |
| T11307 | Domain Adaptation and Few-Shot Learning | Include | Subject is a machine learning method, theory or data-mining task | 32,884 | 54,587 | 45% | — |
| T11689 | Adversarial Robustness in Machine Learning | Include | Subject is a machine learning method, theory or data-mining task | 30,088 | 55,801 | 77% | — |
| T12026 | Explainable Artificial Intelligence (XAI) | Include | Subject is a machine learning method, theory or data-mining task | 24,499 | 50,164 | 79% | — |
| T11273 | Advanced Graph Neural Networks | Include | Subject is a machine learning method, theory or data-mining task | 21,839 | 34,970 | 58% | — |
| T13373 | Data Mining and Machine Learning Applications | Include | Subject is a machine learning method, theory or data-mining task | 19,106 | 62,920 | 36% | Generic label; much applied data mining |
| T13904 | Artificial Intelligence Applications | Include | Subject is a machine learning method, theory or data-mining task | 18,898 | 75,282 | 85% | Generic label; overlaps the applied AI work the definition excludes elsewhere |
| T10320 | Neural Networks and Applications | Include | Subject is a machine learning method, theory or data-mining task | 18,727 | 135,248 | 86% | — |
| T10637 | Advanced Clustering Algorithms Research | Include | Subject is a machine learning method, theory or data-mining task | 17,648 | 76,356 | 17% | Only 17% of abstracts use AI terms: possible off-topic work; Clustering is used widely outside AI research |
| T11512 | Anomaly Detection Techniques and Applications | Include | Subject is a machine learning method, theory or data-mining task | 15,853 | 35,041 | 44% | — |
| T11652 | Imbalanced Data Classification Techniques | Include | Subject is a machine learning method, theory or data-mining task | 13,414 | 28,862 | 68% | — |
| T11612 | Stochastic Gradient Optimization Techniques | Include | Subject is a machine learning method, theory or data-mining task | 11,650 | 24,023 | 61% | — |
| T12535 | Machine Learning and Data Classification | Include | Subject is a machine learning method, theory or data-mining task | 10,134 | 29,515 | 65% | — |
| T11303 | Bayesian Modeling and Causal Inference | Include | Subject is a machine learning method, theory or data-mining task | 7,409 | 44,405 | 22% | Only 22% of abstracts use AI terms: possible off-topic work; Causal inference is shared with statistics and econometrics |
| T12611 | Neural Networks and Reservoir Computing | Include | Subject is a machine learning method, theory or data-mining task | 6,888 | 16,626 | 64% | — |
| T12072 | Machine Learning and Algorithms | Include | Subject is a machine learning method, theory or data-mining task | 6,162 | 27,939 | 48% | — |
| T12814 | Gaussian Processes and Bayesian Inference | Include | Subject is a machine learning method, theory or data-mining task | 5,616 | 15,265 | 37% | Statistical methods; not all of it is AI |
| T11901 | Bayesian Methods and Mixture Models | Include | Subject is a machine learning method, theory or data-mining task | 4,547 | 25,077 | 8% | Only 8% of abstracts use AI terms: possible off-topic work; Statistical methods; not all of it is AI |
| T12761 | Data Stream Mining Techniques | Include | Subject is a machine learning method, theory or data-mining task | 3,138 | 9,202 | 51% | — |
| T12676 | Machine Learning and ELM | Include | Subject is a machine learning method, theory or data-mining task | 3,043 | 10,278 | 49% | — |

### Included: NLP and Language Models (11 topics, 255,384 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10028 | Topic Modeling | Include | Subject is language processing or language modeling | 69,668 | 170,753 | 70% | Name is misleading: holds much of the large language model literature |
| T10664 | Sentiment Analysis and Opinion Mining | Include | Subject is language processing or language modeling | 45,958 | 105,605 | 55% | — |
| T10181 | Natural Language Processing Techniques | Include | Subject is language processing or language modeling | 33,696 | 202,938 | 51% | — |
| T10201 | Speech Recognition and Synthesis | Include | Subject is language processing or language modeling | 29,986 | 143,090 | 43% | Speech signal processing may not use AI terms |
| T11714 | Multimodal Machine Learning Applications | Include | Subject is language processing or language modeling | 28,658 | 64,339 | 62% | Vision subfield topic counted under NLP because it covers text and image models |
| T12031 | Speech and dialogue systems | Include | Subject is language processing or language modeling | 13,512 | 51,660 | 56% | — |
| T12262 | Hate Speech and Cyberbullying Detection | Include | Subject is language processing or language modeling | 11,335 | 22,996 | 55% | — |
| T11550 | Text and Document Classification Technologies | Include | Subject is language processing or language modeling | 10,487 | 37,707 | 57% | — |
| T13083 | Advanced Text Analysis Techniques | Include | Subject is language processing or language modeling | 5,658 | 26,323 | 41% | — |
| T12380 | Authorship Attribution and Profiling | Include | Subject is language processing or language modeling | 4,247 | 15,486 | 50% | — |
| T13629 | Text Readability and Simplification | Include | Subject is language processing or language modeling | 2,179 | 10,872 | 33% | Only 33% of abstracts use AI terms: possible off-topic work |

### Included: Robotics (9 topics, 160,652 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10462 | Reinforcement Learning in Robotics | Include | Subject is robot perception, planning, control or interaction | 38,313 | 90,423 | 90% | — |
| T10191 | Robotics and Sensor-Based Localization | Include | Subject is robot perception, planning, control or interaction | 25,743 | 82,450 | 59% | — |
| T10586 | Robotic Path Planning Algorithms | Include | Subject is robot perception, planning, control or interaction | 25,405 | 73,205 | 57% | — |
| T10653 | Robot Manipulation and Learning | Include | Subject is robot perception, planning, control or interaction | 21,768 | 71,131 | 91% | — |
| T10709 | Social Robot Interaction and HRI | Include | Subject is robot perception, planning, control or interaction | 19,290 | 66,128 | 87% | Taxonomy places it in Social Psychology; human-factors studies are common |
| T10879 | Robotic Locomotion and Control | Include | Subject is robot perception, planning, control or interaction | 10,560 | 53,016 | 91% | Includes exoskeleton and prosthetics work from biomedical engineering |
| T11615 | Control and Dynamics of Mobile Robots | Include | Subject is robot perception, planning, control or interaction | 9,467 | 43,225 | 76% | Classical control papers may involve no learning |
| T13382 | Robotics and Automated Systems | Include | Subject is robot perception, planning, control or interaction | 6,922 | 38,670 | 96% | Includes industrial automation with little AI content |
| T12784 | Modular Robots and Swarm Intelligence | Include | Subject is robot perception, planning, control or interaction | 3,184 | 15,824 | 86% | — |

### Excluded (62 topics, 695,099 works)

| Topic ID | Topic | Decision | Reason | Works 2019–2025 | All years | AI terms | Potential coverage problems |
|---|---|---|---|---:|---:|---:|---|
| T10764 | Privacy-Preserving Technologies in Data | Exclude | Not AI research; placed in this subfield by the taxonomy | 45,834 | 94,639 | 46% | Holds federated learning, which is a machine learning method |
| T10052 | Medical Image Segmentation Techniques | Exclude | Domain is the primary subject, with AI as a tool | 44,754 | 167,968 | 52% | 52% of abstracts use AI terms: possible recall gap; Mostly deep learning segmentation; excluded as a medical domain |
| T10862 | AI in cancer detection | Exclude | Domain is the primary subject, with AI as a tool | 40,051 | 90,328 | 80% | 80% of abstracts use AI terms: possible recall gap; Mostly deep learning methods; excluded as a medical domain |
| T10100 | Metaheuristic Optimization Algorithms Research | Exclude | General optimization or soft computing, outside the target areas | 38,877 | 151,687 | 20% | Search and optimization are classic AI methods |
| T10020 | Quantum Information and Cryptography | Exclude | Not AI research; placed in this subfield by the taxonomy | 38,748 | 135,006 | 3% | — |
| T10682 | Quantum Computing Algorithms and Architecture | Exclude | Not AI research; placed in this subfield by the taxonomy | 32,666 | 92,109 | 24% | — |
| T10237 | Cryptography and Data Security | Exclude | Not AI research; placed in this subfield by the taxonomy | 29,800 | 114,957 | 10% | — |
| T10888 | Augmented Reality Applications | Exclude | Not AI research; placed in this subfield by the taxonomy | 27,269 | 79,785 | 11% | — |
| T11019 | Image Enhancement Techniques | Exclude | Classical image or signal processing, not AI-specific | 19,082 | 51,346 | 35% | — |
| T10388 | Advanced Steganography and Watermarking Techniques | Exclude | Not AI research; placed in this subfield by the taxonomy | 18,507 | 82,145 | 18% | — |
| T10799 | Data Visualization and Analytics | Exclude | Not AI research; placed in this subfield by the taxonomy | 17,596 | 102,681 | 14% | — |
| T10126 | Logic, programming, and type systems | Exclude | Not AI research; placed in this subfield by the taxonomy | 16,997 | 221,138 | 5% | — |
| T11105 | Advanced Image Processing Techniques | Exclude | Classical image or signal processing, not AI-specific | 16,910 | 45,848 | 47% | — |
| T10688 | Image and Signal Denoising Methods | Exclude | Classical image or signal processing, not AI-specific | 16,739 | 72,571 | 34% | — |
| T10951 | Cryptographic Implementations and Security | Exclude | Not AI research; placed in this subfield by the taxonomy | 16,405 | 69,332 | 9% | — |
| T11276 | Solar Radiation and Photovoltaics | Exclude | Not AI research; placed in this subfield by the taxonomy | 16,274 | 68,560 | 40% | — |
| T10638 | Optical measurement and interference techniques | Exclude | Not AI research; placed in this subfield by the taxonomy | 16,031 | 116,389 | 11% | — |
| T12128 | AI in Service Interactions | Exclude | Domain is the primary subject, with AI as a tool | 15,710 | 40,616 | 69% | 69% of abstracts use AI terms: possible recall gap; Holds user studies of chatbots and generative AI |
| T11349 | Music Technology and Sound Studies | Exclude | Not AI research; placed in this subfield by the taxonomy | 13,430 | 120,084 | 19% | — |
| T12260 | Educational Technology and Pedagogy | Exclude | Domain is the primary subject, with AI as a tool | 12,492 | 33,871 | 38% | — |
| T10711 | Target Tracking and Data Fusion in Sensor Networks | Exclude | Not AI research; placed in this subfield by the taxonomy | 12,476 | 66,737 | 12% | — |
| T11017 | Chaos-based Image/Signal Encryption | Exclude | Not AI research; placed in this subfield by the taxonomy | 12,416 | 31,832 | 10% | — |
| T11424 | Security and Verification in Computing | Exclude | Not AI research; placed in this subfield by the taxonomy | 12,074 | 58,883 | 10% | — |
| T13702 | Machine Learning in Healthcare | Exclude | Domain is the primary subject, with AI as a tool | 12,003 | 24,528 | 78% | 78% of abstracts use AI terms: possible recall gap; Machine learning named in the topic; excluded as a healthcare domain |
| T11130 | Coding theory and cryptography | Exclude | Not AI research; placed in this subfield by the taxonomy | 11,997 | 70,355 | 1% | — |
| T12357 | Digital Media Forensic Detection | Exclude | Not AI research; placed in this subfield by the taxonomy | 11,633 | 24,871 | 53% | 53% of abstracts use AI terms: possible recall gap; Holds deepfake detection, which is vision research |
| T11902 | Intelligent Tutoring Systems and Adaptive Learning | Exclude | Domain is the primary subject, with AI as a tool | 11,070 | 56,042 | 42% | Intelligent tutoring is a classic AI application |
| T11165 | Image and Video Quality Assessment | Exclude | Classical image or signal processing, not AI-specific | 8,980 | 38,757 | 33% | Learned quality models are common |
| T10901 | Advanced Data Compression Techniques | Exclude | Classical image or signal processing, not AI-specific | 8,363 | 75,330 | 26% | — |
| T10820 | Fuzzy Logic and Control Systems | Exclude | General optimization or soft computing, outside the target areas | 8,054 | 71,572 | 32% | Fuzzy systems are often counted as soft computing AI |
| T11598 | Internet Traffic Analysis and Secure E-voting | Exclude | Not AI research; placed in this subfield by the taxonomy | 7,638 | 27,141 | 39% | — |
| T12157 | Geochemistry and Geologic Mapping | Exclude | Not AI research; placed in this subfield by the taxonomy | 7,559 | 68,060 | 21% | — |
| T11269 | Algorithms and Data Compression | Exclude | Not AI research; placed in this subfield by the taxonomy | 7,287 | 59,458 | 6% | — |
| T12292 | Graph Theory and Algorithms | Exclude | Not AI research; placed in this subfield by the taxonomy | 6,715 | 25,100 | 15% | — |
| T12131 | Wireless Signal Modulation Classification | Exclude | Not AI research; placed in this subfield by the taxonomy | 6,660 | 14,118 | 69% | 69% of abstracts use AI terms: possible recall gap; Mostly deep learning classifiers applied to radio signals |
| T10639 | Advanced Software Engineering Methodologies | Exclude | Not AI research; placed in this subfield by the taxonomy | 6,384 | 104,252 | 13% | — |
| T12874 | Digital Imaging for Blood Diseases | Exclude | Domain is the primary subject, with AI as a tool | 5,218 | 11,268 | 74% | 74% of abstracts use AI terms: possible recall gap |
| T13398 | Data Analysis with R | Exclude | Not AI research; placed in this subfield by the taxonomy | 5,217 | 33,806 | 7% | — |
| T11975 | Evolutionary Algorithms and Applications | Exclude | General optimization or soft computing, outside the target areas | 5,017 | 38,243 | 51% | 51% of abstracts use AI terms: possible recall gap; Evolutionary computation is often counted as AI |
| T14335 | Educational Robotics and Engineering | Exclude | Domain is the primary subject, with AI as a tool | 4,777 | 27,800 | 93% | 93% of abstracts use AI terms: possible recall gap |
| T13018 | Seismology and Earthquake Studies | Exclude | Not AI research; placed in this subfield by the taxonomy | 4,465 | 22,391 | 51% | 51% of abstracts use AI terms: possible recall gap |
| T13851 | Law, AI, and Intellectual Property | Exclude | Domain is the primary subject, with AI as a tool | 3,700 | 12,068 | 76% | 76% of abstracts use AI terms: possible recall gap; Studies AI itself; similar in kind to the included ethics topic |
| T13559 | Edcuational Technology Systems | Exclude | Domain is the primary subject, with AI as a tool | 3,650 | 16,092 | 13% | — |
| T13650 | Computational Physics and Python Applications | Exclude | Not AI research; placed in this subfield by the taxonomy | 3,054 | 19,791 | 10% | — |
| T14381 | Psychiatry, Mental Health, Neuroscience | Exclude | Not AI research; placed in this subfield by the taxonomy | 2,733 | 15,491 | 57% | 57% of abstracts use AI terms: possible recall gap |
| T13674 | Computer Science and Engineering | Exclude | Not AI research; placed in this subfield by the taxonomy | 1,804 | 15,936 | 33% | — |
| T13062 | Cognitive Computing and Networks | Exclude | Not AI research; placed in this subfield by the taxonomy | 1,766 | 12,547 | 47% | — |
| T12923 | Digital Image Processing Techniques | Exclude | Classical image or signal processing, not AI-specific | 1,471 | 20,568 | 12% | — |
| T14339 | Image Processing and 3D Reconstruction | Exclude | Classical image or signal processing, not AI-specific | 1,332 | 10,373 | 44% | May hold neural 3D reconstruction |
| T12805 | Cognitive Science and Mapping | Exclude | Not AI research; placed in this subfield by the taxonomy | 1,200 | 5,101 | 18% | — |
| T13623 | Linguistic Studies and Language Acquisition | Exclude | Not AI research; placed in this subfield by the taxonomy | 979 | 22,576 | 3% | — |
| T14319 | Currency Recognition and Detection | Exclude | Domain is the primary subject, with AI as a tool | 906 | 3,125 | 60% | — |
| T13734 | Advanced Computational Techniques and Applications | Exclude | Not AI research; placed in this subfield by the taxonomy | 815 | 18,557 | 24% | — |
| T13579 | Image and Video Stabilization | Exclude | Classical image or signal processing, not AI-specific | 576 | 4,138 | 23% | — |
| T13898 | Diverse Interdisciplinary Research Studies | Exclude | Not AI research; placed in this subfield by the taxonomy | 464 | 6,355 | 12% | — |
| T13935 | Mathematical Control Systems and Analysis | Exclude | Not AI research; placed in this subfield by the taxonomy | 391 | 4,167 | 52% | — |
| T14351 | Statistical and Computational Modeling | Exclude | Not AI research; placed in this subfield by the taxonomy | 83 | 684 | 42% | — |
| T13567 | AI and Multimedia in Education | Exclude | Domain is the primary subject, with AI as a tool | 0 | 0 | n/a | — |
| T14175 | Intuitionistic Fuzzy Systems Applications | Exclude | General optimization or soft computing, outside the target areas | 0 | 0 | n/a | — |
| T13514 | Experience-Based Knowledge Management | Exclude | Not AI research; placed in this subfield by the taxonomy | 0 | 0 | n/a | — |
| T14064 | Organizational and Employee Performance | Exclude | Not AI research; placed in this subfield by the taxonomy | 0 | 0 | n/a | — |
| T14413 | Advanced Technologies in Various Fields | Exclude | Not AI research; placed in this subfield by the taxonomy | 0 | 0 | n/a | — |

## Topics outside the review with the most AI-term abstracts

These 20 topics were never reviewed, because they sit outside subfields 1702 and 1707 and are not on the list. Many are applied AI. Full list of 40: `results/tables/ai_definition_candidates.csv`.

| Topic ID | Topic | Abstracts with AI terms | Abstracts | AI terms |
|---|---|---:|---:|---:|
| T10616 | Smart Agriculture and AI | 43,243 | 68,049 | 64% |
| T11396 | Artificial Intelligence in Healthcare | 32,567 | 41,494 | 78% |
| T11636 | Artificial Intelligence in Healthcare and Education | 31,099 | 35,451 | 88% |
| T14414 | Artificial Intelligence in Education | 29,167 | 37,482 | 78% |
| T10400 | Network Security and Intrusion Detection | 28,119 | 46,376 | 61% |
| T10220 | Machine Fault Diagnosis Techniques | 16,126 | 35,628 | 45% |
| T10689 | Remote-Sensing Image Classification | 15,726 | 31,435 | 50% |
| T10667 | Emotion and Mood Recognition | 15,632 | 26,301 | 59% |
| T11326 | Stock Market Forecasting Methods | 14,982 | 21,519 | 70% |
| T10429 | EEG and Brain-Computer Interfaces | 13,776 | 29,785 | 46% |
| T10211 | Computational Drug Discovery Methods | 13,604 | 50,276 | 27% |
| T11948 | Machine Learning in Materials Science | 13,490 | 25,998 | 52% |
| T10502 | Advanced Memory and Neural Computing | 12,525 | 26,174 | 48% |
| T10868 | Soft Robotics and Applications | 11,988 | 14,488 | 83% |
| T10571 | Robotic Mechanisms and Dynamics | 11,462 | 16,179 | 71% |
| T10273 | IoT and Edge/Fog Computing | 11,335 | 35,370 | 32% |
| T11775 | COVID-19 diagnosis using AI | 11,172 | 13,017 | 86% |
| T11438 | Retinal Imaging and Analysis | 10,533 | 16,235 | 65% |
| T10260 | Software Engineering Research | 10,189 | 20,817 | 49% |
| T12111 | Industrial Vision Systems and Defect Detection | 9,982 | 18,595 | 54% |
