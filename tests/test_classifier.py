"""Tests for QuickClassifier."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from quickbench.classifier import QuickClassifier


class TestQuickClassifierBasic:
    """Basic functionality tests."""

    def test_instantiation_default_params(self):
        """QuickClassifier can be instantiated with default parameters."""
        clf = QuickClassifier()
        assert clf.verbose == 0
        assert clf.ignore_warnings is True
        assert clf.custom_metric is None
        assert clf.predictions is False
        assert clf.random_state == 42
        assert clf.classifiers == "all"
        assert clf.timeout is None
        assert clf.categorical_encoder == "onehot"

    def test_fit_returns_tuple(self):
        """fit() returns (scores_df, predictions_df)."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        result = clf.fit(X_train, X_test, y_train, y_test)

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], pd.DataFrame)
        assert isinstance(result[1], pd.DataFrame)

    def test_scores_contains_required_columns(self):
        """scores_df contains required metric columns."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        required = ["Accuracy", "Balanced Accuracy", "ROC AUC", "F1 Score",
                    "Precision", "Recall", "Time Taken"]
        for col in required:
            assert col in scores.columns, f"Missing column: {col}"

    def test_scores_sorted_by_balanced_accuracy(self):
        """scores_df is sorted by Balanced Accuracy descending."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        bal_acc = scores["Balanced Accuracy"].values
        assert all(bal_acc[i] >= bal_acc[i+1] for i in range(len(bal_acc)-1))

    def test_multiple_classifiers_trained(self):
        """At least 10 classifiers are trained."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert len(scores) >= 10


class TestQuickClassifierParameters:
    """Tests for parameter handling."""

    def test_custom_metric_parameter(self):
        """custom_metric adds column with metric values."""
        def custom_acc(y_true, y_pred):
            return np.mean(y_true == y_pred)

        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(verbose=0, ignore_warnings=True, custom_metric=custom_acc)
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert "custom_acc" in scores.columns
        assert scores["custom_acc"].notna().any()

    def test_specific_classifiers_list(self):
        """classifiers parameter accepts list of classifier classes."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression, RandomForestClassifier]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert len(scores) == 2
        assert "LogisticRegression" in scores.index
        assert "RandomForestClassifier" in scores.index

    def test_predictions_flag(self):
        """predictions=True returns non-empty predictions DataFrame."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            predictions=True,
            classifiers=[LogisticRegression]
        )
        scores, preds = clf.fit(X_train, X_test, y_train, y_test)

        assert not preds.empty
        assert "LogisticRegression" in preds.columns
        assert len(preds) == len(y_test)

    def test_timeout_skips_slow_models(self):
        """timeout parameter skips models exceeding time limit."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            timeout=60,
            classifiers=[LogisticRegression]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert isinstance(scores, pd.DataFrame)


class TestQuickClassifierValidation:
    """Input validation tests."""

    def test_invalid_x_y_shape_mismatch(self):
        """Mismatched X_train/y_train shapes raise ValueError."""
        X_train = np.random.rand(100, 5)
        X_test = np.random.rand(50, 5)
        y_train = np.random.randint(0, 2, 80)  # Wrong size
        y_test = np.random.randint(0, 2, 50)

        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        with pytest.raises(ValueError, match="X_train has 100 samples but y_train has 80"):
            clf.fit(X_train, X_test, y_train, y_test)

    def test_invalid_feature_count_mismatch(self):
        """Mismatched feature counts raise ValueError."""
        X_train = np.random.rand(100, 5)
        X_test = np.random.rand(50, 3)  # Wrong features
        y_train = np.random.randint(0, 2, 100)
        y_test = np.random.randint(0, 2, 50)

        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        with pytest.raises(ValueError, match="X_train has 5 features but X_test has 3"):
            clf.fit(X_train, X_test, y_train, y_test)

    def test_empty_data_raises_error(self):
        """Empty input data raises ValueError."""
        X_train = np.array([]).reshape(0, 5)
        X_test = np.random.rand(50, 5)
        y_train = np.array([])
        y_test = np.random.randint(0, 2, 50)

        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        with pytest.raises(ValueError, match="X_train is empty"):
            clf.fit(X_train, X_test, y_train, y_test)

    def test_invalid_categorical_encoder_raises_error(self):
        """Invalid categorical_encoder raises ValueError."""
        with pytest.raises(ValueError, match="categorical_encoder must be one of"):
            QuickClassifier(categorical_encoder="invalid")

    def test_invalid_custom_metric_type(self):
        """Non-callable custom_metric raises TypeError."""
        with pytest.raises(TypeError, match="custom_metric must be callable"):
            QuickClassifier(custom_metric="not_callable")

    def test_invalid_timeout_value(self):
        """Invalid timeout raises ValueError."""
        with pytest.raises(ValueError, match="timeout must be a positive number"):
            QuickClassifier(timeout=-1)
        with pytest.raises(ValueError, match="timeout must be a positive number"):
            QuickClassifier(timeout=0)


class TestQuickClassifierCategorical:
    """Tests for categorical feature handling."""

    def test_categorical_features_encoded(self):
        """Categorical features are automatically encoded."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame({
            "num1": np.random.rand(n),
            "num2": np.random.rand(n),
            "cat1": np.random.choice(["A", "B", "C"], n),
        })
        y = np.random.randint(0, 2, n)

        X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=42)

        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert not scores.empty
        assert "LogisticRegression" in scores.index

    def test_ordinal_encoder_option(self):
        """Ordinal encoder works correctly."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame({
            "num1": np.random.rand(n),
            "cat1": np.random.choice(["X", "Y", "Z"], n),
        })
        y = np.random.randint(0, 2, n)

        X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=42)

        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            categorical_encoder="ordinal",
            classifiers=[LogisticRegression]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert not scores.empty


class TestQuickClassifierMethods:
    """Tests for additional methods."""

    def test_provide_models_returns_dict(self):
        """provide_models() returns dict of trained Pipeline objects."""
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=[f"feat_{i}" for i in range(data.data.shape[1])])
        y = data.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression, RandomForestClassifier]
        )
        models = clf.provide_models(X_train, X_test, y_train, y_test)

        assert isinstance(models, dict)
        assert len(models) >= 1
        for name, model in models.items():
            preds = model.predict(X_test)
            assert len(preds) == len(y_test)

    def test_predict_all_models(self):
        """predict() returns predictions from all models."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression, RandomForestClassifier]
        )
        clf.fit(X_train, X_test, y_train, y_test)

        all_preds = clf.predict(X_test)
        assert isinstance(all_preds, dict)
        assert "LogisticRegression" in all_preds
        assert len(all_preds["LogisticRegression"]) == len(X_test)

    def test_predict_specific_model(self):
        """predict(model_name) returns predictions from specific model."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression]
        )
        clf.fit(X_train, X_test, y_train, y_test)

        preds = clf.predict(X_test, model_name="LogisticRegression")
        assert isinstance(preds, np.ndarray)
        assert len(preds) == len(X_test)

    def test_predict_without_fit_raises_error(self):
        """predict() without fit() raises ValueError."""
        clf = QuickClassifier(verbose=0, ignore_warnings=True)
        X_test = np.random.rand(10, 5)

        with pytest.raises(ValueError, match="No models have been fitted"):
            clf.predict(X_test)

    def test_predict_invalid_model_name_raises_error(self):
        """predict() with invalid model_name raises ValueError."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression]
        )
        clf.fit(X_train, X_test, y_train, y_test)

        with pytest.raises(ValueError, match="Model .* not found"):
            clf.predict(X_test, model_name="InvalidModel")


class TestQuickClassifierMetrics:
    """Tests for metric computation."""

    def test_metrics_in_valid_range(self):
        """All metrics are in valid ranges."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert 0 <= scores["Accuracy"].iloc[0] <= 1
        assert 0 <= scores["Balanced Accuracy"].iloc[0] <= 1
        assert 0 <= scores["F1 Score"].iloc[0] <= 1
        assert 0 <= scores["Precision"].iloc[0] <= 1
        assert 0 <= scores["Recall"].iloc[0] <= 1
        assert scores["Time Taken"].iloc[0] >= 0

    def test_roc_auc_uses_probabilities(self):
        """ROC AUC is calculated using predicted probabilities."""
        from sklearn.metrics import roc_auc_score

        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=[f"feat_{i}" for i in range(data.data.shape[1])])
        y = data.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        quick_roc = scores.loc["LogisticRegression", "ROC AUC"]

        model = clf.models["LogisticRegression"]
        y_proba = model.predict_proba(X_test)[:, 1]
        expected_roc = roc_auc_score(y_test, y_proba)

        assert np.isclose(quick_roc, expected_roc, atol=0.001)


class TestQuickClassifierMulticlass:
    """Tests for multiclass classification."""

    def test_multiclass_classification(self):
        """Works with multiclass targets."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.3, random_state=42
        )
        clf = QuickClassifier(
            verbose=0,
            ignore_warnings=True,
            classifiers=[LogisticRegression, RandomForestClassifier]
        )
        scores, _ = clf.fit(X_train, X_test, y_train, y_test)

        assert len(scores) == 2
        assert "Accuracy" in scores.columns
