# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import SGDClassifier

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """

    if path is None:
        path = (
            Path(__file__).resolve().parent.parent
            / "datasets"
            / "student-mat.csv"
        )

    df = pd.read_csv(path)

    if len(df.columns) == 1:
        df = pd.read_csv(path, sep=";")

    return df

    df = pd.read_csv(path)
    if len(df.columns) == 1:
        df = pd.read_csv(path, sep=";")

    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    mean_g3 = df["G3"].mean()
    median_abs = df["absences"].median()

    return {"mean_G3": mean_g3,"median_absences": median_abs}


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()

    df["at_risk"] = (df["G3"] < 10).astype(int)
    df = df.drop(columns=["G1", "G2", "G3"])

    num_cols = df.select_dtypes(include="number").columns.drop("at_risk")
    cat_cols = df.select_dtypes(exclude="number").columns

    if len(num_cols) > 0:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    if len(num_cols) > 0:
        df[num_cols] = MinMaxScaler(clip=True).fit_transform(df[num_cols])
    df = pd.get_dummies(df, columns=cat_cols, dtype=float)

    return df


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None, k=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    if X_train is None or y_train is None:
        df = preprocess_data(load_data())
        X_train = df.drop(columns=["at_risk"])
        y_train = df["at_risk"]

    X_df = pd.DataFrame(X_train)
    num_cols = X_df.select_dtypes(include="number").columns.tolist()
    cat_cols = X_df.select_dtypes(exclude="number").columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ])

    steps = [
        ("preprocessor", preprocessor)
    ]

    # Phase 2: Feature selection
    if k is not None:
        selector = SelectFromModel(
            GradientBoostingClassifier(random_state=42),
            threshold=-np.inf,
            max_features=k
        )

        steps.append(("feature_selection", selector))

    steps.append((
        "classifier",
        GradientBoostingClassifier(random_state=42)
    ))

    model = Pipeline(steps)

    model.fit(X_train, y_train)

    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class Node:
    """Single node in a binary decision tree (either a split node or a leaf node)."""

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        """
        Store split parameters (feature, threshold, left, right) for internal nodes,
        or a predicted class label (value) for leaf nodes.
        """
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def _gini_impurity(self, y):
        n = len(y)
        if n == 0:
            return 0.0

        impurity = 1.0
        for label in np.unique(y):
            p = np.sum(y == label) / n
            impurity = impurity - p ** 2
        return impurity

    def _majority_label(self, y):
        best_label = y[0]
        best_count = 0
        for label in np.unique(y):
            count = np.sum(y == label)
            if count > best_count:
                best_count = count
                best_label = label
        return int(best_label)

    def _choose_split(self, X, y):
        n_samples, n_features = X.shape
        parent_gini = self._gini_impurity(y)
        best_gain = 0.0
        best_feature = None
        best_threshold = None

        for feat in range(n_features):
            col = X[:, feat]
            values = np.unique(col)

            for i in range(len(values) - 1):
                thresh = 0.5 * (values[i] + values[i + 1])
                left_boolean_mask = col <= thresh
                right_boolean_mask = col > thresh

                n_left = np.sum(left_boolean_mask)
                n_right = np.sum(right_boolean_mask)

                if n_left > 0 and n_right > 0:
                    left_gini = self._gini_impurity(y[left_boolean_mask])
                    right_gini = self._gini_impurity(y[right_boolean_mask])
                    weighted_gini = (n_left / n_samples) * left_gini + (n_right / n_samples) * right_gini
                    gain = parent_gini - weighted_gini

                    if gain > best_gain:
                        best_gain = gain
                        best_feature = feat
                        best_threshold = float(thresh)

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth=0):
        majority = self._majority_label(y)

        if len(y) <= 1 or len(np.unique(y)) == 1:
            return Node(value=majority)

        if self.max_depth is not None and depth >= self.max_depth:
            return Node(value=majority)

        best_feature, best_threshold = self._choose_split(X, y)

        if best_feature is None:
            return Node(value=majority)

        left_boolean_mask = X[:, best_feature] <= best_threshold
        right_boolean_mask = X[:, best_feature] > best_threshold

        left_child = self._build_tree(X[left_boolean_mask], y[left_boolean_mask], depth + 1)
        right_child = self._build_tree(X[right_boolean_mask], y[right_boolean_mask], depth + 1)

        return Node(feature=best_feature,
            threshold=best_threshold,
            left=left_child,
            right=right_child)

    def _predict_row(self, row, node):
        while node.value is None:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        self.tree = self._build_tree(X_arr, y_arr, depth=0)
        return self

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        if self.tree is None:
            raise ValueError("DecisionTree must be fitted before calling predict().")

        X_arr = np.asarray(X, dtype=float)
        predictions = []
        for row in X_arr:
            pred = self._predict_row(row, self.tree)
            predictions.append(pred)

        return np.array(predictions, dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n_samples = len(X_arr)
        sample_size = n_samples if self.sample_size is None else int(self.sample_size)
        rng = np.random.RandomState(self.random_state)

        self.trees = []
        for _ in range(self.n_estimators):
            indices = rng.choice(n_samples, size=sample_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_arr[indices], y_arr[indices])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        if not self.trees:
            raise ValueError("RandomForest must be fitted before calling predict().")

        X_arr = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X_arr) for tree in self.trees])

        predictions = []
        for i in range(len(X_arr)):
            votes = all_preds[:, i]
            best_label = votes[0]
            best_count = 0
            for label in np.unique(votes):
                count = np.sum(votes == label)
                if count > best_count:
                    best_count = count
                    best_label = label
            predictions.append(int(best_label))

        return np.array(predictions, dtype=int)

            # Phase 2 stacking probability updates
    def predict_proba(self, X):

        if not self.trees:
            raise ValueError("RandomForest must be fitted first.")

        X_arr = np.asarray(X, dtype=float)

        all_preds = np.array([
            tree.predict(X_arr) for tree in self.trees
        ])

        probability_at_risk = np.mean(all_preds == 1, axis=0)

        probability_not_at_risk = 1 - probability_at_risk

        return np.column_stack((
            probability_not_at_risk,
            probability_at_risk
        ))
	# -------------------------
# Phase 2 updates
# -------------------------

    def feature_importance(X_train, y_train):

        model = GradientBoostingClassifier(random_state=42)

        model.fit(X_train, y_train)

        importance = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_
        })

        importance = importance.sort_values(
            by="importance",
            ascending=False
        )

        return importance.reset_index(drop=True)
    def select_features(X_train, X_test, y_train, k):

        importance = feature_importance(X_train, y_train)

        selected_features = importance.head(k)["feature"].tolist()

        X_train_selected = X_train[selected_features]

        X_test_selected = X_test[selected_features]

        return X_train_selected, X_test_selected, selected_features
# -------------------------
# Phase 2: did it work?
# -------------------------

def evaluate_feature_selection():

    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    df = load_data()

    y = (df["G3"] < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3"])

    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for k in [None, 5, 10, 15, 20]:

        accuracy = []
        precision = []
        recall = []
        f1 = []

        for train_idx, test_idx in folds.split(X, y):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model = train_gb_pipeline(
                X_train, y_train, k=k
            )

            predictions = model.predict(X_test)

            accuracy.append(
                accuracy_score(y_test, predictions)
            )

            precision.append(
                precision_score(y_test, predictions, zero_division=0)
            )

            recall.append(
                recall_score(y_test, predictions, zero_division=0)
            )

            f1.append(
                f1_score(y_test, predictions, zero_division=0)
            )

        results.append({
            "Features": "All" if k is None else k,
            "Accuracy": np.mean(accuracy),
            "Precision": np.mean(precision),
            "Recall": np.mean(recall),
            "F1": np.mean(f1)
        })

    return pd.DataFrame(results)
    # -------------------------
# Phase 2: Stacking
# -------------------------

def train_stacking(
    X_train,
    y_train,
    k=10,
    online=False,
    balanced=True,
    learning_rate="invscaling"
):

    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    meta_features = np.zeros((len(X_train), 3))

    for train_idx, val_idx in folds.split(X_train, y_train):

        X_fit = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]

        y_fit = y_train.iloc[train_idx]

        gb = train_gb_pipeline(X_fit, y_fit, k=k)

        X_fit_selected = gb[:-1].transform(X_fit)
        X_val_selected = gb[:-1].transform(X_val)

        rf = RandomForest(n_estimators=10)
        rf.fit(X_fit_selected, y_fit)

        lr = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

        lr.fit(X_fit_selected, y_fit)

        meta_features[val_idx, 0] = (
            rf.predict_proba(X_val_selected)[:, 1]
        )

        meta_features[val_idx, 1] = (
            gb.predict_proba(X_val)[:, 1]
        )

        meta_features[val_idx, 2] = (
            lr.predict_proba(X_val_selected)[:, 1]
        )

        # Train the meta-classifier
    if online:

        class_counts = np.bincount(y_train)

        weights = {
            0: len(y_train) / (2 * class_counts[0]),
            1: len(y_train) / (2 * class_counts[1])
        }

        meta_model = SGDClassifier(
            loss="log_loss",
            learning_rate=learning_rate,
            eta0=0.01 if learning_rate == "constant" else 0.1,
            power_t=0.25,
            class_weight=weights,
            random_state=42,
            max_iter=1000
        )

    else:

        meta_model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced" if balanced else None
        )

    meta_model.fit(meta_features, y_train)

    meta_model.fit(meta_features, y_train)

    gb = train_gb_pipeline(X_train, y_train, k=k)

    X_selected = gb[:-1].transform(X_train)

    rf = RandomForest(n_estimators=10)
    rf.fit(X_selected, y_train)

    lr = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    lr.fit(X_selected, y_train)

    return rf, gb, lr, meta_model

def predict_stacking(models, X_test):

    rf, gb, lr, meta_model = models

    X_selected = gb[:-1].transform(X_test)

    rf_probs = rf.predict_proba(X_selected)[:, 1]

    gb_probs = gb.predict_proba(X_test)[:, 1]

    lr_probs = lr.predict_proba(X_selected)[:, 1]

    meta_features = np.column_stack((
        rf_probs,
        gb_probs,
        lr_probs
    ))

    predictions = meta_model.predict(meta_features)

    return predictions


def evaluate_stacking(balanced=True):

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    df = load_data()

    X = df.drop(columns=["G1", "G2", "G3"])
    y = (df["G3"] < 10).astype(int)

    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for k in [None, 5, 10, 15, 20]:

        accuracy = []
        precision = []
        recall = []
        f1 = []

        for train_idx, test_idx in folds.split(X, y):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            models = train_stacking(
                X_train, y_train, k=k,
                balanced=balanced
            )

            predictions = predict_stacking(
                models, X_test
            )

            accuracy.append(
                accuracy_score(y_test, predictions)
            )

            precision.append(
                precision_score(y_test, predictions, zero_division=0)
            )

            recall.append(
                recall_score(y_test, predictions, zero_division=0)
            )

            f1.append(
                f1_score(y_test, predictions, zero_division=0)
            )

        results.append({
            "Features": "All" if k is None else k,
            "Accuracy": np.mean(accuracy),
            "Precision": np.mean(precision),
            "Recall": np.mean(recall),
            "F1": np.mean(f1)
        })

        print("Completed:", k, flush=True)

    return pd.DataFrame(results)

    # -------------------------
# Phase 2 updates Online Learning
# -------------------------

def get_meta_features(models, X):

    rf, gb, lr, _ = models

    X_selected = gb[:-1].transform(X)

    rf_probs = rf.predict_proba(X_selected)[:, 1]

    gb_probs = gb.predict_proba(X)[:, 1]

    lr_probs = lr.predict_proba(X_selected)[:, 1]

    return np.column_stack((
        rf_probs,
        gb_probs,
        lr_probs
    ))

def update_online_model(models, X_new, y_new):

    rf, gb, lr, meta_model = models

    meta_features = get_meta_features(models, X_new)

    meta_model.partial_fit(
        meta_features,
        y_new,
        classes=np.array([0, 1])
    )

    return rf, gb, lr, meta_model

    # -------------------------
# Phase 2 online learning testing
# -------------------------

def evaluate_online_learning(k=15, learning_rate="invscaling"):

    from copy import deepcopy
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score
    )

    df = load_data()

    X = df.drop(columns=["G1", "G2", "G3"])
    y = (df["G3"] < 10).astype(int)

    results = []

    for seed in [42, 43, 44, 45, 46]:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=seed,
            stratify=y
        )

        X_base, X_new, y_base, y_new = train_test_split(
            X_train, y_train,
            test_size=0.5,
            random_state=seed,
            stratify=y_train
        )

        static_model = train_stacking(
            X_base,
            y_base,
            k=k,
            online=True,
            learning_rate=learning_rate
        )

        online_model = deepcopy(static_model)

        batches = np.array_split(
            np.arange(len(X_new)), 4
        )

        for batch_number, indices in enumerate(batches, 1):

            X_batch = X_new.iloc[indices]
            y_batch = y_new.iloc[indices]

            # Evaluate both models before updating
            for name, model in [
                ("Static", static_model),
                ("Online", online_model)
            ]:

                predictions = predict_stacking(
                    model, X_batch
                )

                results.append({
                    "Seed": seed,
                    "Stage": f"Batch {batch_number}",
                    "Model": name,
                    "Accuracy": accuracy_score(
                        y_batch, predictions
                    ),
                    "Precision": precision_score(
                        y_batch, predictions, zero_division=0
                    ),
                    "Recall": recall_score(
                        y_batch, predictions, zero_division=0
                    ),
                    "F1": f1_score(
                        y_batch, predictions, zero_division=0
                    )
                })

            # Update only the online model
            online_model = update_online_model(
                online_model,
                X_batch,
                y_batch
            )

        # Evaluate both models on the final test set
        for name, model in [
            ("Static", static_model),
            ("Online", online_model)
        ]:

            predictions = predict_stacking(model, X_test)

            results.append({
                "Seed": seed,
                "Stage": "Final",
                "Model": name,
                "Accuracy": accuracy_score(
                    y_test, predictions
                ),
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1": f1_score(
                    y_test, predictions, zero_division=0
                )
            })

        print("Completed seed:", seed, flush=True)

    return pd.DataFrame(results)