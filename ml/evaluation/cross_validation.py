import sys
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from ml.logger import logger
from ml.exception import CustomException


class ModelCrossValidation:

    def __init__(self, X_train, y_train, preprocessor):
        self.X_train = X_train
        self.y_train = y_train
        self.preprocessor = preprocessor

    def create_pipeline(self, model):

        return Pipeline([
            ("preprocessor", clone(self.preprocessor)),
            ("model", model)
        ])

    def evaluate_models(self):

        try:
            logger.info("Starting 5-Fold Cross Validation")

            base_models = [
                ("lr", LogisticRegression(max_iter=1000, random_state=42)),
                ("knn", KNeighborsClassifier(n_neighbors=5)),
                ("nb", GaussianNB()),
                ("dt", DecisionTreeClassifier(random_state=42)),
                ("rf", RandomForestClassifier(
                    n_estimators=100, random_state=42
                )),
                ("svm", SVC(
                    kernel="rbf",
                    probability=True,
                    random_state=42
                )),
                ("xgb", XGBClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=42,
                    eval_metric="logloss"
                ))
            ]

            models = {
                "Logistic Regression": self.create_pipeline(
                    LogisticRegression(max_iter=1000, random_state=42)
                ),

                "KNN": self.create_pipeline(
                    KNeighborsClassifier(n_neighbors=5)
                ),

                "Naive Bayes": self.create_pipeline(
                    GaussianNB()
                ),

                "Decision Tree": self.create_pipeline(
                    DecisionTreeClassifier(random_state=42)
                ),

                "Random Forest": self.create_pipeline(
                    RandomForestClassifier(
                        n_estimators=100, random_state=42
                    )
                ),

                "SVM": self.create_pipeline(
                    SVC(kernel="rbf", random_state=42)
                ),

                "XGBoost": self.create_pipeline(
                    XGBClassifier(
                        n_estimators=100,
                        learning_rate=0.1,
                        max_depth=3,
                        random_state=42,
                        eval_metric="logloss"
                    )
                ),

                "Voting Ensemble": self.create_pipeline(
                    VotingClassifier(
                        estimators=[
                            (name, clone(model))
                            for name, model in base_models
                        ],
                        voting="soft"
                    )
                ),

                "Stacking Ensemble": self.create_pipeline(
                    StackingClassifier(
                        estimators=[
                            (name, clone(model))
                            for name, model in base_models
                        ],
                        final_estimator=LogisticRegression(
                            max_iter=1000
                        ),
                        cv=5
                    )
                )
            }

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            results = []

            for model_name, model in models.items():

                logger.info(
                    f"Starting cross-validation for {model_name}"
                )

                scores = cross_val_score(
                    model,
                    self.X_train,
                    self.y_train,
                    cv=cv,
                    scoring="accuracy"
                )

                results.append({
                    "Model": model_name,
                    "Fold 1": scores[0],
                    "Fold 2": scores[1],
                    "Fold 3": scores[2],
                    "Fold 4": scores[3],
                    "Fold 5": scores[4],
                    "Mean Accuracy": scores.mean(),
                    "Std Deviation": scores.std()
                })

                logger.info(
                    f"{model_name} Mean CV Accuracy: "
                    f"{scores.mean():.4f}"
                )

            results_df = pd.DataFrame(results)

            print("\n--- 5-Fold Cross Validation Results ---")
            print(results_df.to_string(index=False))

            logger.info("5-Fold Cross Validation completed successfully")

            return results_df

        except Exception as e:
            logger.exception("Error during Cross Validation")
            raise CustomException(e, sys) from e