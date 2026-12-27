
import sys
import re
import pandas as pd

from ml.logger import logger
from ml.exception import CustomException


class FeatureEngineering:

    def __init__(self, df):

        self.df = df.copy()
        self.target_column = "classification"

    def transform_data(self):

        try:

            logger.info("Feature engineering started.")

            # 1. Clean column names
            self.df.columns = (
                self.df.columns
                .astype(str)
                .str.strip()
            )

            # 2. Remove unnecessary ID columns
            id_columns = [
                col for col in self.df.columns
                if col.lower() == "id"
            ]

            if id_columns:

                self.df.drop(
                    columns=id_columns,
                    inplace=True
                )

                logger.info(f"Removed ID columns: {id_columns}")

            # 3. Convert numerical columns stored as strings
            numerical_columns = ["pcv", "wc", "rc"]

            for col in numerical_columns:

                if col in self.df.columns:

                    self.df[col] = pd.to_numeric(
                        self.df[col],
                        errors="coerce"
                    )

            # 4. Clean categorical values
            categorical_columns = self.df.select_dtypes(
                include=["object", "category", "str"]
            ).columns

            for col in categorical_columns:

                if col != self.target_column:

                    self.df[col] = self.df[col].apply(
                        lambda x: x.strip()
                        if isinstance(x, str) else x
                    )

            # 5. Validate target column
            if self.target_column not in self.df.columns:

                raise ValueError(
                    f"Target column '{self.target_column}' not found."
                )

            # 6. Clean target labels
            self.df[self.target_column] = (
                self.df[self.target_column]
                .astype(str)
                .str.strip()
                .str.lower()
                .apply(lambda x: re.sub(r"\s+", "", x))
            )

            # 7. Encode target labels
            target_mapping = {
                "ckd": 1,
                "notckd": 0
            }

            self.df[self.target_column] = (
                self.df[self.target_column]
                .map(target_mapping)
            )

            if self.df[self.target_column].isnull().any():

                raise ValueError(
                    "Unknown or invalid target labels found."
                )

            # 8. Separate independent and dependent variables
            X = self.df.drop(
                columns=[self.target_column]
            )

            y = self.df[self.target_column].astype(int)

            if X.empty:

                raise ValueError(
                    "No independent features available."
                )

            # 9. Identify numerical features
            numerical_features = X.select_dtypes(
                include=["number"]
            ).columns.tolist()

            # 10. Identify categorical features
            categorical_features = X.select_dtypes(
                include=["object", "category", "str"]
            ).columns.tolist()

            # 11. Log feature information
            logger.info(f"Feature shape: {X.shape}")
            logger.info(f"Target shape: {y.shape}")

            logger.info(
                f"Numerical features: {numerical_features}"
            )

            logger.info(
                f"Categorical features: {categorical_features}"
            )

            logger.info(
                f"Target distribution:\n{y.value_counts()}"
            )

            logger.info(
                "Feature engineering completed successfully."
            )

            return X, y

        except Exception as e:

            logger.exception(
                "Error occurred during feature engineering."
            )

            raise CustomException(e, sys) from e
