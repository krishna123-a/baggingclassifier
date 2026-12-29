# baggingclassifier
import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import BaggingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1. Create dataset
X, y = make_classification(
    n_samples=5000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Train single Decision Tree
single_tree = DecisionTreeClassifier(
    random_state=42
)

single_tree.fit(X_train, y_train)

# 4. Train Bagging model
bagging_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    max_samples=1.0,
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

bagging_model.fit(X_train, y_train)

# 5. Predictions
single_pred = single_tree.predict(X_test)
bagging_pred = bagging_model.predict(X_test)

# 6. Evaluation function
def evaluate_model(name, y_true, y_pred):

    print("\n", name)

    print("Accuracy:",
          accuracy_score(y_true, y_pred))

    print("Precision:",
          precision_score(y_true, y_pred))

    print("Recall:",
          recall_score(y_true, y_pred))

    print("F1 Score:",
          f1_score(y_true, y_pred))


evaluate_model(
    "Single Decision Tree",
    y_test,
    single_pred
)

evaluate_model(
    "Bagging Classifier",
    y_test,
    bagging_pred
)

print("OOB Score:", bagging_model.oob_score_)
