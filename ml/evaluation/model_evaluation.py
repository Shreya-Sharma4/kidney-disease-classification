
import sys
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from ml.logger import logger
from ml.exception import CustomException


class ModelEvaluation:

    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test

    def evaluate_model(self):

        try:
            logger.info("Starting Logistic Regression evaluation")

            y_pred = self.model.predict(self.X_test)

            accuracy = accuracy_score(self.y_test, y_pred)
            confusion = confusion_matrix(self.y_test, y_pred)
            report = classification_report(
                self.y_test,
                y_pred,
                target_names=["Not CKD", "CKD"]
            )

            logger.info(f"Logistic Regression Accuracy: {accuracy:.4f}")

            print("\n--- Logistic Regression Evaluation ---")
            print(f"Accuracy: {accuracy * 100:.2f}%")
            print("\nConfusion Matrix:")
            print(confusion)
            print("\nClassification Report:")
            print(report)

            return accuracy

        except Exception as e:
            logger.exception("Error during model evaluation")
            raise CustomException(e, sys) from e
