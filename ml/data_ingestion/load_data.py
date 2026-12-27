import sys
import pandas as pd

from pathlib import Path
from ml.logger import logger
from ml.exception import CustomException


class DataIngestion:

    def __init__(self):

        self.BASE_DIR = Path(__file__).resolve().parents[2]

        self.DATA_PATH = (
            self.BASE_DIR / "data" / "raw" / "kidney_disease.csv"
        )

    def load_data(self):

        try:

            logger.info("Data ingestion started.")

            # Load dataset
            df = pd.read_csv(self.DATA_PATH)

            logger.info("Dataset loaded successfully.")
            logger.info(f"Dataset shape: {df.shape}")

            # Validate dataset
            if df.empty:
                raise ValueError("Dataset is empty.")

            if "classification" not in df.columns:
                raise ValueError("Target column not found.")

            logger.info(f"Missing values:\n{df.isnull().sum()}")
            logger.info(f"Duplicate rows: {df.duplicated().sum()}")

            logger.info("Data ingestion completed.")

            return df

        except Exception as e:

            logger.exception("Error during data ingestion.")

            raise CustomException(e, sys) from e