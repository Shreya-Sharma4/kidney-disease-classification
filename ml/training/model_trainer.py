
import sys
from sklearn.linear_model import LogisticRegression
from ml.logger import logger
from ml.exception import CustomException
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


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

    def train_knn(self):

        try:
            logger.info("Starting KNN training")

            model = KNeighborsClassifier(
                n_neighbors=5,
                metric="minkowski",
                p=2
            )

            model.fit(self.X_train, self.y_train)

            logger.info("KNN training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during KNN training")
            raise CustomException(e, sys) from e


    def train_naive_bayes(self):

        try:
            logger.info("Starting Naive Bayes training")

            model = GaussianNB()

            model.fit(self.X_train, self.y_train)

            logger.info("Naive Bayes training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during Naive Bayes training")
            raise CustomException(e, sys) from e

    def train_decision_tree(self):

        try:
            logger.info("Starting Decision Tree training")

            model = DecisionTreeClassifier(
                random_state=42
            )

            model.fit(self.X_train, self.y_train)

            logger.info("Decision Tree training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during Decision Tree training")
            raise CustomException(e, sys) from e

    def train_random_forest(self):

        try:
            logger.info("Starting Random Forest training")

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

            model.fit(self.X_train, self.y_train)

            logger.info("Random Forest training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during Random Forest training")
            raise CustomException(e, sys) from e

    def train_svm(self):
        try:
            logger.info("Starting SVM training")

            model = SVC(
                kernel="rbf",
                random_state=42
            )

            model.fit(self.X_train, self.y_train)

            logger.info("SVM training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during SVM training")
            raise CustomException(e, sys) from e

    def train_xgboost(self):

        try:
            logger.info("Starting XGBoost training")

            model = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42,
                eval_metric="logloss"
            )

            model.fit(self.X_train, self.y_train)

            logger.info("XGBoost training completed successfully")

            return model

        except Exception as e:
            logger.exception("Error during XGBoost training")
            raise CustomException(e, sys) from e