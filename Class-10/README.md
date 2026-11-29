# Class 10: Train-Test Split and Data Leakage Prevention

## Overview

This lesson covers how to divide datasets correctly, evaluate machine learning models fairly, and prevent information from leaking into the training process.

The accompanying Jupyter Notebook demonstrates train-test splitting, three-way validation workflows, stratified sampling, cross-validation, imbalanced classification, and Scikit-learn preprocessing pipelines.

## Learning Objectives

By the end of this class, you should understand:

- Why testing a model on training data produces unreliable results
- How to separate data into training, validation, and test sets
- When to use stratified sampling
- How K-Fold and stratified K-Fold cross-validation work
- The difference between target leakage and preprocessing leakage
- How to handle imbalanced classification datasets
- How to build a reusable, leak-free Scikit-learn pipeline

## Topics Covered

### 1. Data Splitting

- Training set for learning model parameters
- Validation set for model selection and hyperparameter tuning
- Test set for final, unbiased evaluation
- Two-way split for basic model evaluation
- Three-way split for tuning and final testing

### 2. Stratified Sampling

Stratified sampling preserves the proportion of each target class across the generated splits. It is especially important for imbalanced datasets.

The notebook uses:

```python
train_test_split(X, y, test_size=0.20, stratify=y)
```

### 3. Cross-Validation

Cross-validation provides a more reliable performance estimate by repeatedly training and validating the model on different subsets of the data.

Topics include:

- K-Fold cross-validation
- Stratified K-Fold cross-validation
- `cross_val_score`
- ROC-AUC evaluation

### 4. Data Leakage

The notebook explains two common types of leakage:

- **Target leakage:** when a feature contains information available only after the prediction outcome is known
- **Train-test contamination:** when preprocessing learns information from both training and test data

To prevent leakage, preprocessing should be fitted only on the training data and applied to the validation or test data afterward.

### 5. Imbalanced Data

Because imbalanced datasets can make accuracy misleading, the lesson discusses:

- The accuracy paradox
- Cost-sensitive learning with `class_weight="balanced"`
- Precision, recall, F1-score, and ROC-AUC
- Resampling approaches such as SMOTE and SMOTE-Tomek
- Keeping test and validation data untouched by resampling

### 6. Scikit-learn Pipelines

The notebook demonstrates an end-to-end preprocessing and modeling pipeline using:

- `SimpleImputer`
- `StandardScaler`
- `OneHotEncoder`
- `ColumnTransformer`
- `Pipeline`
- Logistic regression

```python
from sklearn.pipeline import Pipeline

full_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(class_weight="balanced"))
])

full_pipeline.fit(X_train, y_train)
```

The pipeline guarantees that preprocessing parameters are learned strictly from the training split.

## Notebook File

- [Class_10_Train_Test_Split_and_Data_Leakage_Prevention.ipynb](./Class_10_Train_Test_Split_and_Data_Leakage_Prevention.ipynb)

## Key Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Main Libraries Used

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    KFold,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
```

## How to Run

1. Open the Jupyter Notebook in Jupyter Notebook, JupyterLab, Google Colab, or VS Code.
2. Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

3. Run the cells from top to bottom.

## Key Takeaways

- Never evaluate a model using data it has already seen during training.
- Split the data before fitting preprocessing transformations.
- Use stratified splitting for classification datasets with imbalanced classes.
- Use a three-way split when hyperparameter tuning is required.
- Prefer stratified cross-validation for more reliable classification results.
- Remove or avoid features that cause target leakage.
- Never apply SMOTE or another resampling method to test or validation data.
- Package preprocessing and modeling into a Scikit-learn pipeline for production-ready, leak-free workflows.
