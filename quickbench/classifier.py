"""QuickClassifier - Train and benchmark multiple classification models."""

import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils import all_estimators
from tqdm import tqdm

ENCODER_OPTIONS = ("onehot", "ordinal", "target", "binary")

SKIP_CLASSIFIERS = frozenset([
    "ClassifierChain",
    "MultiOutputClassifier",
    "OneVsOneClassifier",
    "OneVsRestClassifier",
    "OutputCodeClassifier",
    "VotingClassifier",
    "StackingClassifier",
])


def _get_all_classifiers() -> List[Tuple[str, Any]]:
    """Get all sklearn classifiers excluding problematic ones."""
    classifiers = []
    for name, cls in all_estimators():
        if not issubclass(cls, ClassifierMixin):
            continue
        if name in SKIP_CLASSIFIERS:
            continue
        classifiers.append((name, cls))
    return classifiers


def _check_inputs(
    X_train: Any, X_test: Any, y_train: Any, y_test: Any
) -> None:
    """Validate input data shapes and types."""
    if hasattr(X_train, "shape") and hasattr(y_train, "shape"):
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(
                f"X_train has {X_train.shape[0]} samples but y_train has {y_train.shape[0]} samples"
            )
    if hasattr(X_test, "shape") and hasattr(y_test, "shape"):
        if X_test.shape[0] != y_test.shape[0]:
            raise ValueError(
                f"X_test has {X_test.shape[0]} samples but y_test has {y_test.shape[0]} samples"
            )
    if hasattr(X_train, "shape") and hasattr(X_test, "shape"):
        if len(X_train.shape) > 1 and len(X_test.shape) > 1:
            if X_train.shape[1] != X_test.shape[1]:
                raise ValueError(
                    f"X_train has {X_train.shape[1]} features but X_test has {X_test.shape[1]} features"
                )
    if hasattr(X_train, "__len__") and len(X_train) == 0:
        raise ValueError("X_train is empty")
    if hasattr(X_test, "__len__") and len(X_test) == 0:
        raise ValueError("X_test is empty")


def _to_dataframe(
    X_train: Union[pd.DataFrame, np.ndarray],
    X_test: Union[pd.DataFrame, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convert arrays to DataFrames with consistent column names."""
    if isinstance(X_train, np.ndarray):
        cols = [f"feat_{i}" for i in range(X_train.shape[1])]
        X_train = pd.DataFrame(X_train, columns=cols)
        X_test = pd.DataFrame(X_test, columns=cols)
    return X_train, X_test


def _split_by_cardinality(
    df: pd.DataFrame, cols: pd.Index, threshold: int = 10
) -> Tuple[pd.Index, pd.Index]:
    """Split categorical columns by cardinality."""
    cols = pd.Index(cols)
    high_card = df[cols].nunique() > threshold
    return cols[~high_card], cols[high_card]


def _build_encoder_pipeline(encoder_type: str, cardinality: str) -> Pipeline:
    """Build an encoding pipeline for categorical features."""
    imputer = SimpleImputer(strategy="constant", fill_value="missing")

    if encoder_type == "onehot":
        if cardinality == "low":
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        else:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif encoder_type == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif encoder_type == "target":
        try:
            from category_encoders import TargetEncoder
            encoder = TargetEncoder(handle_unknown="value", handle_missing="value")
        except ImportError:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    elif encoder_type == "binary":
        try:
            from category_encoders import BinaryEncoder
            encoder = BinaryEncoder(handle_unknown="value", handle_missing="value")
        except ImportError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        raise ValueError(f"categorical_encoder must be one of {ENCODER_OPTIONS}, got '{encoder_type}'")

    return Pipeline([("imputer", imputer), ("encoder", encoder)])


def _create_preprocessor(df: pd.DataFrame, encoder_type: str) -> ColumnTransformer:
    """Create a preprocessing transformer for the data."""
    numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    cat_low, cat_high = _split_by_cardinality(df, cat_cols)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])

    cat_low_pipeline = _build_encoder_pipeline(encoder_type, "low")
    cat_high_pipeline = _build_encoder_pipeline(encoder_type, "high")

    transformers = [
        ("num", numeric_pipeline, numeric_cols),
        ("cat_low", cat_low_pipeline, cat_low),
        ("cat_high", cat_high_pipeline, cat_high),
    ]

    return ColumnTransformer(transformers, remainder="passthrough")


class QuickClassifier:
    """Train and benchmark multiple classification models.

    Parameters
    ----------
    verbose : int, default=0
        Set to positive value to show progress bar.
    ignore_warnings : bool, default=True
        Suppress sklearn warnings during model fitting.
    custom_metric : callable or None, default=None
        Custom function f(y_true, y_pred) for additional scoring.
    predictions : bool, default=False
        If True, return predictions DataFrame alongside scores.
    random_state : int, default=42
        Random seed for reproducibility.
    classifiers : list or "all", default="all"
        List of classifier classes or "all" for all available.
    timeout : float or None, default=None
        Maximum seconds per model. Models exceeding this are skipped.
    categorical_encoder : str, default="onehot"
        Encoding for categorical features: "onehot", "ordinal", "target", "binary".

    Attributes
    ----------
    models : dict
        Trained Pipeline objects keyed by model name.
    errors : dict
        Exceptions encountered during training, keyed by model name.
    """

    def __init__(
        self,
        verbose: int = 0,
        ignore_warnings: bool = True,
        custom_metric: Optional[Callable] = None,
        predictions: bool = False,
        random_state: int = 42,
        classifiers: Union[str, List] = "all",
        timeout: Optional[float] = None,
        categorical_encoder: str = "onehot",
    ):
        if categorical_encoder not in ENCODER_OPTIONS:
            raise ValueError(
                f"categorical_encoder must be one of {ENCODER_OPTIONS}, got '{categorical_encoder}'"
            )
        if custom_metric is not None and not callable(custom_metric):
            raise TypeError(f"custom_metric must be callable, got {type(custom_metric)}")
        if timeout is not None and (not isinstance(timeout, (int, float)) or timeout <= 0):
            raise ValueError(f"timeout must be a positive number, got {timeout}")

        self.verbose = verbose
        self.ignore_warnings = ignore_warnings
        self.custom_metric = custom_metric
        self.predictions = predictions
        self.random_state = random_state
        self.classifiers = classifiers
        self.timeout = timeout
        self.categorical_encoder = categorical_encoder
        self.models: Dict[str, Pipeline] = {}
        self.errors: Dict[str, Exception] = {}
        self._feature_names: Optional[List[str]] = None

    def _get_classifier_list(self) -> List[Tuple[str, Any]]:
        """Get the list of classifiers to train."""
        all_clf = _get_all_classifiers()

        if self.classifiers == "all":
            return all_clf

        if isinstance(self.classifiers, list):
            if len(self.classifiers) > 0 and isinstance(self.classifiers[0], str):
                return [(name, cls) for name, cls in all_clf if name in self.classifiers]
            else:
                return [(cls.__name__, cls) for cls in self.classifiers]

        raise ValueError("classifiers must be 'all' or a list")

    def _compute_metrics(
        self, pipeline: Pipeline, X_test: pd.DataFrame, y_test: Any
    ) -> Dict[str, Any]:
        """Compute classification metrics."""
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted")

        roc = None
        try:
            if hasattr(pipeline, "predict_proba"):
                y_proba = pipeline.predict_proba(X_test)
                if y_proba.shape[1] == 2:
                    roc = roc_auc_score(y_test, y_proba[:, 1])
                else:
                    roc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
            elif hasattr(pipeline, "decision_function"):
                roc = roc_auc_score(y_test, pipeline.decision_function(X_test))
        except Exception:
            pass

        return {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "roc_auc": roc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
        }

    def fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fit all classifiers and return benchmark results.

        Parameters
        ----------
        X_train : array-like
            Training features.
        X_test : array-like
            Test features.
        y_train : array-like
            Training labels.
        y_test : array-like
            Test labels.

        Returns
        -------
        scores : pd.DataFrame
            Metrics for each model sorted by Balanced Accuracy.
        predictions : pd.DataFrame
            Predictions from each model (empty if predictions=False).
        """
        _check_inputs(X_train, X_test, y_train, y_test)
        X_train, X_test = _to_dataframe(X_train, X_test)
        self._feature_names = list(X_train.columns)

        preprocessor = _create_preprocessor(X_train, self.categorical_encoder)
        clf_list = self._get_classifier_list()

        results = []
        preds_dict: Dict[str, np.ndarray] = {}

        with warnings.catch_warnings():
            if self.ignore_warnings:
                warnings.simplefilter("ignore")

            iterator = tqdm(clf_list, disable=(self.verbose == 0))
            for name, clf_class in iterator:
                start = time.time()
                try:
                    kwargs = {}
                    try:
                        if "random_state" in clf_class().get_params():
                            kwargs["random_state"] = self.random_state
                    except Exception:
                        pass

                    pipe = Pipeline([
                        ("preprocessor", preprocessor),
                        ("classifier", clf_class(**kwargs)),
                    ])

                    pipe.fit(X_train, y_train)
                    elapsed = time.time() - start

                    if self.timeout is not None and elapsed > self.timeout:
                        continue

                    self.models[name] = pipe
                    metrics = self._compute_metrics(pipe, X_test, y_test)
                    metrics["name"] = name
                    metrics["time"] = elapsed

                    if self.custom_metric is not None:
                        try:
                            y_pred = pipe.predict(X_test)
                            metrics["custom"] = self.custom_metric(y_test, y_pred)
                        except Exception:
                            metrics["custom"] = None

                    results.append(metrics)

                    if self.predictions:
                        preds_dict[name] = pipe.predict(X_test)

                except Exception as e:
                    self.errors[name] = e

        if not results:
            return pd.DataFrame(), pd.DataFrame()

        rows = []
        for r in results:
            row = {
                "Model": r["name"],
                "Accuracy": r["accuracy"],
                "Balanced Accuracy": r["balanced_accuracy"],
                "ROC AUC": r["roc_auc"],
                "F1 Score": r["f1"],
                "Precision": r["precision"],
                "Recall": r["recall"],
            }
            if self.custom_metric is not None:
                row[self.custom_metric.__name__] = r.get("custom")
            row["Time Taken"] = r["time"]
            rows.append(row)

        scores = pd.DataFrame(rows)
        scores = scores.sort_values("Balanced Accuracy", ascending=False).set_index("Model")

        preds_df = pd.DataFrame(preds_dict) if self.predictions else pd.DataFrame()
        return scores, preds_df

    def provide_models(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
    ) -> Dict[str, Pipeline]:
        """Return trained model pipelines.

        If fit() has not been called, it will be invoked automatically.
        """
        if not self.models:
            self.fit(X_train, X_test, y_train, y_test)
        return self.models

    def predict(
        self,
        X_test: Union[pd.DataFrame, np.ndarray],
        model_name: Optional[str] = None,
    ) -> Union[Dict[str, np.ndarray], np.ndarray]:
        """Make predictions using fitted models.

        Parameters
        ----------
        X_test : array-like
            Test features.
        model_name : str or None, default=None
            Specific model to use. If None, returns predictions from all models.

        Returns
        -------
        dict or ndarray
            Predictions from specified model or dict of all predictions.
        """
        if not self.models:
            raise ValueError("No models have been fitted yet. Please call fit() first.")

        if isinstance(X_test, np.ndarray):
            if self._feature_names is not None:
                X_test = pd.DataFrame(X_test, columns=self._feature_names)
            else:
                cols = [f"feat_{i}" for i in range(X_test.shape[1])]
                X_test = pd.DataFrame(X_test, columns=cols)

        if model_name is not None:
            if model_name not in self.models:
                raise ValueError(
                    f"Model '{model_name}' not found. Available models: {list(self.models.keys())}"
                )
            return self.models[model_name].predict(X_test)

        return {name: model.predict(X_test) for name, model in self.models.items()}
