# Todo

## Plan
Implement the ML benchmarking library in three phases: (1) Build the classifier benchmarking feature which is the most user-facing capability, (2) Add regressor benchmarking which shares the same core architecture, (3) Add cross-validation support. Each phase delivers complete, testable functionality.

## Tasks
- [>] Task 1: Implement classifier benchmarking that trains multiple classification models and returns a DataFrame of performance metrics (quickbench/classifier.py + tests/test_classifier.py)
- [ ] Task 2: Implement regressor benchmarking that trains multiple regression models and returns a DataFrame with R-squared, Adjusted R-squared, and RMSE (quickbench/regressor.py + tests/test_regressor.py)
- [ ] Task 3: Add cross-validation support that computes mean and standard deviation of metrics across folds (modify existing files)
