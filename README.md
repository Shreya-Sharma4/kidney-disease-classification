
# Kidney Disease Classification

A modular Machine Learning classification project that aims to
predict Chronic Kidney Disease (CKD) using patient medical data.

## Project Overview

This project explores multiple classification algorithms and
compares their performance using machine learning evaluation
techniques.

## Dataset

- Dataset: Kidney Disease Dataset
- Total Records: 400
- Total Original Columns: 26
- Target Column: classification

### Target Variable

| Value | Class |
|---|---|
| 1 | CKD |
| 0 | Not CKD |

## Classification Algorithms

The following algorithms are planned:

1. Logistic Regression
2. K-Nearest Neighbors
3. Naive Bayes
4. Decision Tree
5. Random Forest
6. Support Vector Machine
7. XGBoost
8. Voting Classifier
9. Stacking Classifier

## Project Workflow

1. Data Ingestion
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Data Preprocessing
5. Train-Test Split
6. Model Training
7. Cross-Validation
8. Model Evaluation
9. Model Comparison

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Django

## Project Structure

```text
classification/
│
├── classification/
├── predictor/
├── ml/
│   ├── data_ingestion/
│   ├── eda/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   ├── logger.py
│   └── exception.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── logs/
├── static/
├── templates/
│
├── main.py
├── manage.py
├── requirements.txt
├── setup.py
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd classification
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install project package

```bash
pip install -e .
```

## Run the Project

Execute the machine learning pipeline:

```bash
python main.py
```

To start the Django development server:

```bash
python manage.py runserver
```

## Current Development Status

- [x] Project structure
- [x] Data ingestion
- [x] Exploratory Data Analysis
- [x] Feature Engineering
- [x] Data Preprocessing Pipeline
- [x] Train-Test Split
- [ ] Model Training
- [ ] Cross-Validation
- [ ] Model Evaluation
- [ ] Model Comparison
- [ ] Django UI Integration

## Logging and Exception Handling

The project uses a centralized logging system to record
execution information and errors.

Custom exception handling is implemented to provide
meaningful error details during execution.

## Future Scope

- Train and compare multiple classification algorithms.
- Implement cross-validation.
- Evaluate models using classification metrics.
- Build a basic Django user interface.
- Integrate the best-performing model for predictions.

## Disclaimer

This project is developed for educational purposes.
It is not a clinically validated medical diagnostic system.
