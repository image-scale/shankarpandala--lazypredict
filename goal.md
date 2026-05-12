# Goal

## Project
quickbench — a Python library for rapid ML model benchmarking.

## Description
This library enables users to quickly benchmark multiple machine learning models with minimal code. It automatically trains and evaluates many scikit-learn compatible classification and regression models to help identify which algorithms work best for a given dataset without requiring manual parameter tuning.

Key capabilities:
- Train and evaluate 30+ classification models in one call
- Train and evaluate 30+ regression models in one call
- Automatic data preprocessing (numeric scaling, categorical encoding)
- Support for multiple categorical encoding strategies (onehot, ordinal, target, binary)
- Cross-validation support
- Custom metric evaluation
- Model timeout to skip slow-fitting models
- Return trained model pipelines for further use
- Prediction with fitted models

## Scope
- 6 production source files to implement
- 2 test files to write
- Reproduce core supervised learning functionality (classification and regression benchmarking)
