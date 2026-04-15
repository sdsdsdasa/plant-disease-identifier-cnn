# Plant Disease Identifier
Public portfolio version of a CNN-based plant disease classification project with a Gradio web app

This repository is a public portfolio version of a plant disease classification project developed as part of university coursework. The project uses a convolutional neural network (CNN) to classify plant leaf images into disease categories, includes training and evaluation pipelines in PyTorch, and provides a Gradio interface for interactive prediction. My work focused on the model pipeline, training and testing workflow, and the image-based prediction app. This public version contains the shareable code, model structure, and evaluation outputs, with private or institution-only materials removed.



## Demo
- Demo Video: [Project Demonstration](https://drive.google.com/file/d/1bPNXyuyJSplFdw6S4MzXnYa24rYwWGbH/view?usp=sharing)
- Live Demo (Hugging Face Spaces): [Try the App](https://huggingface.co/spaces/sdsdsdasa/Plant_Disease_Identifier)

![pic1](assets/pic1.png)
![pic2](assets/pic2.png)


## Project Context

- Type: Coursework project
- Institution: King’s College London
- Original repository: Private / institution-hosted repository
- This repository: Public portfolio version prepared to showcase the technical work



## My Contribution

My main contributions to this project were:

- Led the technical coordination of the team and managed the GitHub development workflow
- Reviewed and merged pull requests, helping maintain consistency across the codebase
- Contributed to core machine learning pipeline development, including data preparation, model training, and evaluation
- Built the Hugging Face Space deployment independently for interactive model demonstration
- Built ClearML-based tracking for training and testing experiments independently
- Carried out code review and final integration checks before submission
- Contributed to repository management and project documentation

This was a collaborative team project. The items above reflect the areas where I had primary responsibility.

## Features

- Plant leaf disease classification across 39 classes
- CNN model implemented in PyTorch
- Training pipeline with data augmentation and checkpointing
- Evaluation pipeline with accuracy, precision, recall, F1, and confusion matrix output
- Gradio web app for interactive prediction
- Batch prediction support for multiple uploaded images
- Example gallery and class example display in the UI

## Tech Stack
- **Languages:** Python
- **Machine Learning / Data:** PyTorch, Torchvision, Hugging Face Datasets, NumPy, Pandas, Scikit-learn
- **Visualisation / Interface:** Gradio, Matplotlib
- **Development Tools:** pip, virtual environments
- **Dataset:** PlantVillage

## Results

The included evaluation output reports:

- Test accuracy: **97.70%**
- Top-3 accuracy: **99.87%**
- Top-5 accuracy: **99.95%**
- Macro F1: **0.9693**
- Evaluated on **8,318** test samples across **39** classes

These figures are taken from the included evaluation output in `outputs/test_metrics.json`.

## Repository Scope

This repository is a cleaned public version of the original project. It includes the main shareable code, model architecture, app interface, and evaluation outputs needed to understand the project.

Not included in this version:
- private coursework submission materials
- institution-only links and internal repository references
- team-private working documents
- restricted or non-shareable project files
- secrets, credentials, and internal tracking resources


### Included artifacts
- `outputs/confusion_matrix.png` - evaluation visualisation
- `outputs/test_metrics.json` - summary performance metrics

### App functionality
The Gradio app supports:
- single image prediction
- batch image prediction
- model selection from available checkpoints
- top-5 class probability output
- example images for predicted classes

## Setup

### Prerequisites

* Python 3.8+
* `pip`
* Optional: GPU for faster training
* Internet access for automatic dataset download from Hugging Face

### Installation

1. Clone the repository:

```bash
git clone <your-public-repo-url>
cd plant-disease-identifier-cnn
```

2. Create and activate a virtual environment:

**Mac / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (CMD / PowerShell)**

```bash
py -m venv venv
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Additional Setup Notes

* The dataset is downloaded automatically when running the scripts
* GPU is used if available, otherwise the project runs on CPU
* Model checkpoints are stored in `checkpoints/`
* Metrics and visualisations are saved in `outputs/`

## Running the Project

### Run the web app

```bash
python app/app.py
```

Windows:

```bash
py app/app.py
```

### Train the model

```bash
python scripts/train.py
```

Windows:

```bash
py scripts/train.py
```

### Evaluate the model

```bash
python scripts/test.py
```

Windows:

```bash
py scripts/test.py
```

Results are saved to the `outputs/` folder.

### Note

This public version is intended primarily for portfolio and demonstration purposes. Some original environment-specific, institutional, or non-shareable materials are intentionally omitted.

## Project Structure

* `src/` - core source code
* `src/models/` - CNN model definition
* `src/data/` - dataset loading and preprocessing
* `scripts/` - training and testing scripts
* `app/` - Gradio web application
* `checkpoints/` - saved model checkpoints
* `outputs/` - metrics, visualisations, and generated results
* `requirements.txt` - project dependencies
* `README.md` - project overview
* `assets/` - demo screenshots


## Team

This project was developed as a team coursework project at King’s College London. This public repository focuses on the components I contributed and the materials approved for sharing.

## Academic Note

This repository is provided for portfolio and demonstration purposes only. It should not be copied, reused, or submitted as academic work.