
import sys

from sklearn.model_selection import train_test_split

from ml.logger import logger
from ml.exception import CustomException


class DataSplitter:

    def __init__(self, X, y):

        self.X = X
        self.y = y

    def split_data(self):

        try:

            logger.info("Train-test splitting started.")

            X_train, X_test, y_train, y_test = train_test_split(
                self.X,
                self.y,
                test_size=0.20,
                random_state=42,
                stratify=self.y
            )

            logger.info(f"Training features shape: {X_train.shape}")
            logger.info(f"Testing features shape: {X_test.shape}")
            logger.info(f"Training target shape: {y_train.shape}")
            logger.info(f"Testing target shape: {y_test.shape}")

            logger.info(
                f"Training class distribution:\n{y_train.value_counts()}"
            )

            logger.info(
                f"Testing class distribution:\n{y_test.value_counts()}"
            )

            logger.info("Train-test splitting completed.")

            return X_train, X_test, y_train, y_test

        except Exception as e:

            logger.exception("Error during train-test splitting.")

            raise CustomException(e, sys) from e
