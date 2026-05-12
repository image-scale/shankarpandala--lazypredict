# Acceptance Criteria

## Task 1: Classifier Benchmarking

### Acceptance Criteria
- [ ] QuickClassifier class can be instantiated with default parameters
- [ ] fit() accepts X_train, X_test, y_train, y_test and returns (scores_df, predictions_df)
- [ ] scores_df contains columns: Accuracy, Balanced Accuracy, ROC AUC, F1 Score, Precision, Recall, Time Taken
- [ ] scores_df is sorted by Balanced Accuracy in descending order
- [ ] Multiple classifiers (at least 10) are trained and scored
- [ ] verbose=0 suppresses progress output
- [ ] ignore_warnings=True suppresses sklearn warnings
- [ ] custom_metric parameter allows adding a custom scoring function
- [ ] classifiers parameter accepts a list of specific classifier classes to use
- [ ] predictions=True returns predictions in the second DataFrame
- [ ] Invalid input shapes (X_train/y_train mismatch) raise ValueError
- [ ] Empty input data raises ValueError
- [ ] Invalid categorical_encoder raises ValueError
- [ ] timeout parameter skips models that exceed the time limit
- [ ] Categorical features are automatically encoded
- [ ] Numeric features are scaled with StandardScaler
- [ ] provide_models() returns dict of trained Pipeline objects
- [ ] predict() method makes predictions with fitted models
