
import sys
import joblib
import pandas as pd
from pathlib import Path

from ml.logger import logger
from ml.exception import CustomException


class ModelPredictor:

    def __init__(self):
        self.model_dir = Path(__file__).resolve().parents[2] / "models"
        self.preprocessor_path = self.model_dir / "preprocessor.pkl"

        self.model_files = {
            "Logistic Regression": "logistic_regression.pkl",
            "KNN": "knn.pkl",
            "Naive Bayes": "naive_bayes.pkl",
            "Decision Tree": "decision_tree.pkl",
            "Random Forest": "random_forest.pkl",
            "SVM": "svm.pkl",
            "XGBoost": "xgboost.pkl",
            "Voting Ensemble": "voting_ensemble.pkl",
            "Stacking Ensemble": "stacking_ensemble.pkl"
        }

    def load_model(self, model_name):

        try:
            if model_name not in self.model_files:
                raise ValueError(f"Invalid model name: {model_name}")

            model_path = self.model_dir / self.model_files[model_name]

            model = joblib.load(model_path)
            preprocessor = joblib.load(self.preprocessor_path)

            logger.info(f"{model_name} loaded successfully.")

            return model, preprocessor

        except Exception as e:
            logger.exception("Error occurred while loading model.")
            raise CustomException(e, sys) from e

    def predict(self, model_name, input_data):

        try:
            model, preprocessor = self.load_model(model_name)

            # Convert input into DataFrame
            if isinstance(input_data, dict):
                input_data = pd.DataFrame([input_data])

            # Preprocess input data
            processed_data = preprocessor.transform(input_data)

            # Generate prediction
            prediction = model.predict(processed_data)[0]

            result = "CKD" if prediction == 1 else "Not CKD"

            logger.info(
                f"Prediction completed using {model_name}: {result}"
            )

            return result

        except Exception as e:
            logger.exception("Error occurred during prediction.")
            raise CustomException(e, sys) from e
