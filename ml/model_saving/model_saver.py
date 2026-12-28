import os
import sys
import joblib
from pathlib import Path

from ml.logger import logger
from ml.exception import CustomException


class ModelSaver:

    def __init__(self, models, preprocessor):
        self.models = models
        self.preprocessor = preprocessor

        self.model_dir = Path(__file__).resolve().parents[2] / "models"
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def save_models(self):

        try:
            saved_paths = {}

            # Save all trained models
            for model_name, model in self.models.items():

                file_name = model_name.lower().replace(" ", "_") + ".pkl"
                file_path = self.model_dir / file_name

                joblib.dump(model, file_path)

                saved_paths[model_name] = str(file_path)

                logger.info(f"{model_name} saved successfully.")

            # Save preprocessing pipeline
            preprocessor_path = self.model_dir / "preprocessor.pkl"

            joblib.dump(self.preprocessor, preprocessor_path)

            saved_paths["Preprocessor"] = str(preprocessor_path)

            logger.info("Preprocessor saved successfully.")
            logger.info("All models and preprocessing pipeline saved.")

            return saved_paths

        except Exception as e:
            logger.exception("Error occurred while saving models.")
            raise CustomException(e, sys) from e