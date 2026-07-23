# Sugar Patient Detection

Diabetes detection using Logistic Regression, trained on the Pima Indians Diabetes dataset.

## Overview

This project trains a logistic regression classifier to predict whether a patient is diabetic based on diagnostic measurements such as glucose level, blood pressure, BMI, and age. It covers data cleaning, model training, evaluation, and visualization of results.

## Features

- Cleans biologically implausible zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` by replacing them with the column mean
- 80/20 train-test split with feature scaling via `StandardScaler`
- Logistic Regression model with accuracy score and a full classification report
- Confusion matrix and feature importance plots saved as PNG images
- Example prediction on a new, unseen patient

## Dataset

`data/diabetes.csv` — the Pima Indians Diabetes dataset, with the following columns:

`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

`Outcome` is the target: `1` = diabetic, `0` = not diabetic.

## Setup

```bash
git clone https://github.com/dineshkumarturpti/sugar-patient-detection
cd sugar-patient-detection
pip install -r requirements.txt
python sugar_detection.py
```

## Output

Running the script prints dataset stats, model accuracy, and a classification report to the console, and saves two plots:

- `confusion_matrix.png` — confusion matrix heatmap
- `feature_importance.png` — logistic regression coefficients by feature

## Tech stack

Python, pandas, numpy, scikit-learn, matplotlib, seaborn
