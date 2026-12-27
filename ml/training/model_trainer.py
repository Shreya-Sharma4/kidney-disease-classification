
import sys
from sklearn.linear_model import LogisticRegression

from ml.logger import logger
from ml.exception import CustomException


class ModelTrainer:

    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def train_logistic_regression(self):

        try:
            logger.info("Starting Logistic Regression training")

            model = LogisticRegression(
                max_iter=1000,
                random_state=42
            )

            model.fit(self.X_train, self.y_train)

            logger.info("Logistic Regression training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during Logistic Regression training")
            raise CustomException(e, sys) from e

