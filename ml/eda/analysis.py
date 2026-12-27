
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ml.logger import logger
from ml.exception import CustomException


class EDA:

    def __init__(self, df):

        self.df = df.copy()

    def analyze_data(self):

        try:

            logger.info("EDA started.")

            # 1. Dataset Overview
            logger.info(f"Dataset Shape: {self.df.shape}")
            logger.info(f"Dataset Columns: {self.df.columns.tolist()}")

            # 2. Statistical Summary
            logger.info(
                f"Statistical Summary:\n{self.df.describe(include='all')}"
            )

            # 3. Data Types
            logger.info(f"Data Types:\n{self.df.dtypes}")

            # 4. Missing Values
            logger.info(f"Missing Values:\n{self.df.isnull().sum()}")

            # 5. Duplicate Analysis
            logger.info(
                f"Duplicate Rows: {self.df.duplicated().sum()}"
            )

            # 6. Clean Target Labels
            target = (
                self.df["classification"]
                .astype(str)
                .str.strip()
                .str.lower()
                .str.replace(r"\s+", "", regex=True)
            )

            # 7. Target Distribution
            target_distribution = target.value_counts()

            logger.info(
                f"Target Distribution:\n{target_distribution}"
            )

            # 8. Numerical and Categorical Columns
            numerical_columns = self.df.select_dtypes(
                include=["int64", "float64"]
            ).columns.tolist()

            # Exclude ID column
            numerical_columns = [
                col for col in numerical_columns
                if col != "id"
            ]

            categorical_columns = self.df.select_dtypes(
                include=["object", "category", "str"]
            ).columns.tolist()

            # 9. Create Correlation DataFrame
            correlation_df = self.df.copy()

            # Convert numerical values stored as strings
            for col in ["pcv", "wc", "rc"]:

                if col in correlation_df.columns:

                    correlation_df[col] = pd.to_numeric(
                        correlation_df[col],
                        errors="coerce"
                    )

            # Encode target variable
            correlation_df["classification"] = target.map({
                "ckd": 1,
                "notckd": 0
            })

            # Remove ID from correlation
            correlation_df = correlation_df.drop(
                columns=["id"],
                errors="ignore"
            )

            # 10. Correlation Analysis
            correlation = correlation_df.corr(
                numeric_only=True
            )

            logger.info(
                f"Numerical Columns: {numerical_columns}"
            )

            logger.info(
                f"Categorical Columns: {categorical_columns}"
            )

            logger.info(
                f"Correlation Matrix:\n{correlation}"
            )

            # 11. Target Distribution Plot
            plt.figure(figsize=(7, 5))

            sns.countplot(x=target)

            plt.title("Kidney Disease Class Distribution")
            plt.xlabel("Classification")
            plt.ylabel("Count")
            plt.tight_layout()
            plt.show()

            # 12. Correlation Heatmap
            plt.figure(figsize=(14, 10))

            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                fmt=".2f"
            )

            plt.title("Feature Correlation Heatmap")
            plt.tight_layout()
            plt.show()

            logger.info("EDA completed successfully.")

            return {
                "shape": self.df.shape,
                "summary": self.df.describe(include="all"),
                "missing_values": self.df.isnull().sum(),
                "duplicates": self.df.duplicated().sum(),
                "target_distribution": target_distribution,
                "numerical_columns": numerical_columns,
                "categorical_columns": categorical_columns,
                "correlation": correlation
            }

        except Exception as e:

            logger.exception("Error occurred during EDA.")

            raise CustomException(e, sys) from e
