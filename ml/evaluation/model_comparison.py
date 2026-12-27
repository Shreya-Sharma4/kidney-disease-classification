import sys
import time
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from ml.logger import logger
from ml.exception import CustomException


class ModelComparison:

    def __init__(
        self,
        models,
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        cv_results
    ):
        self.models = models
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.preprocessor = preprocessor
        self.cv_results = cv_results

    def compare_models(self):

        try:
            logger.info("Starting Model Comparison")

            results = []

            for model_name, model in self.models.items():

                logger.info(f"Comparing {model_name}")

                pipeline = Pipeline([
                    ("preprocessor", clone(self.preprocessor)),
                    ("model", clone(model))
                ])

                start_time = time.time()

                pipeline.fit(self.X_train, self.y_train)

                training_time = time.time() - start_time

                y_pred = pipeline.predict(self.X_test)

                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(
                    self.y_test, y_pred, zero_division=0
                )
                recall = recall_score(
                    self.y_test, y_pred, zero_division=0
                )
                f1 = f1_score(
                    self.y_test, y_pred, zero_division=0
                )

                cv_accuracy = self.cv_results.loc[
                    self.cv_results["Model"] == model_name,
                    "Mean Accuracy"
                ].iloc[0]

                results.append({
                    "Model": model_name,
                    "CV Accuracy": cv_accuracy,
                    "Test Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1 Score": f1,
                    "Training Time (sec)": training_time
                })

            comparison_df = pd.DataFrame(results)

            comparison_df = comparison_df.sort_values(
                by="CV Accuracy",
                ascending=False
            ).reset_index(drop=True)

            print("\n--- Model Comparison Results ---")
            print(
                comparison_df.to_string(
                    index=False,
                    formatters={
                        "CV Accuracy": "{:.4f}".format,
                        "Test Accuracy": "{:.4f}".format,
                        "Precision": "{:.4f}".format,
                        "Recall": "{:.4f}".format,
                        "F1 Score": "{:.4f}".format,
                        "Training Time (sec)": "{:.4f}".format
                    }
                )
            )

            logger.info("Model Comparison completed successfully")

            return comparison_df

        except Exception as e:
            logger.exception("Error during Model Comparison")
            raise CustomException(e, sys) from e