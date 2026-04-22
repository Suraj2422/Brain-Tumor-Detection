# Brain Tumor Detection Project

This project explores the application of data analysis and machine learning in the medical imaging domain. It is designed to classify MRI images into tumor-related categories and provide a simple web-based interface for inference.

## Project Overview

The goal of this project is to demonstrate how structured data and image-based analysis can be used to support medical decision-making. By working with MRI scan data, the project highlights the role of data preprocessing, feature extraction, model training, and evaluation in building an AI-assisted classification system.

## Why This Project Matters

This work sits at the intersection of:
- Data analysis and exploratory understanding of medical image data
- Machine learning for pattern recognition
- Healthcare technology and decision support
- Practical application of analytical workflows in a real-world problem

## Project Structure

- `main.py` - Flask application for uploading MRI images and returning predictions
- `index.html` - Front-end interface for user interaction
- `brain_tumour_detection.ipynb` - Notebook containing the analysis workflow and experimentation
- `Brain Tumor MRI Dataset/` - Image dataset used for training and evaluation
- `tests/` - Basic validation tests for the application

## Data Science and Analysis Focus

This project reflects a strong data science perspective through its use of:
- Dataset preparation and organization
- Image-based feature extraction
- Model training and prediction
- Evaluation of classification outputs
- A simple analytical pipeline from raw input to meaningful result

Although it is presented as a practical application, the project is grounded in analysis-driven thinking: understanding data, transforming it into usable features, and deriving actionable outcomes from model predictions.

## How It Works

1. MRI images are collected from the dataset.
2. Image data is processed into a format suitable for analysis.
3. A classification model is trained to recognize patterns associated with different tumor categories.
4. New images can be uploaded through the web interface for prediction.

## Installation

Create and activate a virtual environment, then install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python main.py
```

Then open your browser and visit:

```text
http://127.0.0.1:5000
```

## Notes

This project is intended as a practical example of applying analytical methods to medical image classification. It is suitable for learning, experimentation, and demonstrating how data science concepts can be translated into a working application.
