
import sys
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from ml.logger import logger
from ml.exception import CustomException


class ModelEvaluation:

    def __init__(self, model, X_test, y_test, model_name):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.model_name = model_name

    def evaluate_model(self):

        try:
            logger.info(f"Starting {self.model_name} evaluation")

            y_pred = self.model.predict(self.X_test)

            accuracy = accuracy_score(self.y_test, y_pred)
            confusion = confusion_matrix(self.y_test, y_pred)

            report = classification_report(
                self.y_test,
                y_pred,
                target_names=["Not CKD", "CKD"]
            )

            logger.info(
                f"{self.model_name} Accuracy: {accuracy:.4f}"
            )

            print(f"\n--- {self.model_name} Evaluation ---")
            print(f"Accuracy: {accuracy * 100:.2f}%")
            print("\nConfusion Matrix:")
            print(confusion)
            print("\nClassification Report:")
            print(report)

            return accuracy

        except Exception as e:
            logger.exception(
                f"Error during {self.model_name} evaluation"
            )
            raise CustomException(e, sys) from e
