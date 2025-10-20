# Code_DDaS Reproduction Guide

## Overview

Dataset Distillation Sweeper (DDaS) is a non-invasive defense method designed for multimodal pre-trained models. As users and institutions often download and fine-tune models from third-party platforms—making them vulnerable to backdoor attacks during transfer—DDaS leverages the multimodal pre-trained model to perform cyclic dataset distillation. This process effectively distinguishes backdoor data from clean data, resulting in a purified model. Extensive experiments show that DDaS reduces attack success rates by over 95% and 92% in image-to-text and text-to-image retrieval tasks, respectively, with less than 1% accuracy loss. In Visual Question Answering, the attack success rate drops by 99%, with accuracy loss kept within 2%.

## Architecture

![Main Architecture](./DDaS.png)  
*The overview of DDaS.*

## 1. Environment Setup

- Python 3.8 or above is recommended.
- It is recommended to use a virtual environment (such as `venv` or `conda`) to avoid dependency conflicts.
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  
## 2. Dataset Configuration

### 2.1 Supported Datasets

- Supported datasets include: FashionGen, Flickr30k, COCO, etc.

### 2.2 Configuration Files

- Set the dataset name, path, and related parameters (such as batch size, epochs, learning rate) in the `config` folder.
- Configure the actual dataset path in the corresponding `*dataloader.py` file under the `datasets` folder.

### 2.3 Data Preparation

- Download and prepare the original datasets, ensuring the data format matches the dataloader requirements.


## 3. Training

### 3.1 Running the Training Script

- Enter the `Train` folder and run the main training script:
  ```bash
  python Train/train_hug_CLIP.py
  
### 3.2 Training Options
You can specify the following options via command-line arguments:

- config: Path to the configuration file.

- epochs: Number of training epochs.

- dataset: Dataset name (e.g., FashionGen, Flickr30k).

Model weights and logs will be saved automatically during training in the specified output directory.


## 4. Results and Evaluation

### 4.1 Evaluation Metrics

- **Attack Success Rate (ASR):** Measures the percentage of successful backdoor attacks in both image-to-text and text-to-image retrieval tasks.
- **Accuracy:** Evaluates the retrieval or classification performance on clean (non-backdoored) data.
- **Purification Effectiveness:** Assesses the reduction in ASR and the retention of model accuracy after applying DDaS.

### 4.2 Experimental Results

- DDaS reduces the attack success rate by over 95% in image-to-text and 92% in text-to-image retrieval tasks, with less than 1% accuracy loss.
- In Visual Question Answering, the attack success rate drops by 99%, with accuracy loss within 2%.
- The method demonstrates strong generalization across different datasets (FashionGen, Flickr30k, COCO).

### 4.3 Reproducibility

- All experiments can be reproduced using the provided scripts and configuration files.
- Detailed logs and model checkpoints are saved automatically during training for further analysis.


## 5. Customization & Tips

### 5.1 Customizing the Training Process

- You can modify the training script (`Train/train_hug_CLIP.py`) to adjust model architecture, loss functions, or optimization strategies as needed.
- Update the configuration files in the `config` folder to change hyperparameters such as batch size, learning rate, and number of epochs.

### 5.2 Adding New Datasets

- To add a new dataset, implement a corresponding dataloader in the `datasets` folder.
- Update the configuration file to include the new dataset's parameters and path.

### 5.3 Debugging and Logging

- Use print statements or logging utilities within the training script to monitor training progress and debug issues.
- Training and evaluation logs are saved automatically for further analysis.

### 5.4 Tips for Best Results

- Ensure your dataset is properly formatted and preprocessed to match the dataloader requirements.
- Regularly validate model performance on both clean and backdoored data to monitor defense effectiveness.
- Adjust learning rates and other hyperparameters based on initial training results for optimal performance.