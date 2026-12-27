
import sys
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from ml.logger import logger
from ml.exception import CustomException


class DataPreprocessing:

    def __init__(self, X):

        self.X = X.copy()

        self.numerical_features = self.X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        self.categorical_features = self.X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        self.preprocessor = None

    def create_preprocessor(self):

        try:

            logger.info("Data preprocessing started.")

            # Numerical pipeline
            numerical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )

            # Categorical pipeline
            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]
            )

            # Combine pipelines
            self.preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "numerical",
                        numerical_pipeline,
                        self.numerical_features
                    ),
                    (
                        "categorical",
                        categorical_pipeline,
                        self.categorical_features
                    )
                ],
                remainder="drop"
            )

            logger.info(
                f"Numerical features: {self.numerical_features}"
            )

            logger.info(
                f"Categorical features: {self.categorical_features}"
            )

            logger.info(
                "Preprocessing pipeline created successfully."
            )

            return self.preprocessor

        except Exception as e:

            logger.exception(
                "Error occurred during preprocessing."
            )

            raise CustomException(e, sys) from e
