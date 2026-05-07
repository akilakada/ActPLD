# ActPLD: A Point-Light Display Benchmark for Evaluating MLLMs

This repository contains the dataset, evaluation scorers, and inference code for the **ActPLD Benchmark**, a novel evaluation suite designed to test the spatiotemporal and biological motion perception capabilities of Multimodal Large Language Models (MLLMs).

By evaluating models on abstract Point-Light Displays (PLDs) of human actions, ActPLD moves beyond static image understanding to probe the fundamental temporal and spatial reasoning limits of current state-of-the-art vision-language models.

## 🚀 Updates
- **[Ongoing]** We are currently uploading the codebase! 
- **[Added]** The full curated dataset of 228 PLD action sequences.
- **[Added]** Evaluation code and automated scorers for both the 3-Alternative Forced Choice (3-AFC) and Chain-of-Thought (CoT) matching tasks.
- **[Coming Soon]** Full inference scripts for evaluating open-source (e.g., LLaVA, Qwen) and proprietary (e.g., GPT-4o, Gemini) models.

## 📊 Dataset Overview
The ActPLD dataset consists of 228 carefully curated human motion sequences represented purely as moving joint coordinates (Point-Light Displays). 
* **Format:** [Specify format, e.g., `.mp4` videos or `.gif`]
* **Annotations:** Each sequence is paired with ground-truth action labels and three distinct action choices for the 3-AFC task.

## 🛠️ Repository Structure
* `/dataset/`: Contains the 228 PLD action sequences and the corresponding JSON annotation files.
* `/scorers/`: Contains the evaluation scripts.
* `/scripts/`: (WIP) Python scripts to run inferences

## ⚙️ Getting Started (Evaluation)

### 1. Installation
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/YOUR-USERNAME/ActPLD.git
cd ActPLD
pip install -r requirements.txt
