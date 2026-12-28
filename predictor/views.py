
import sys
import pandas as pd
import numpy as np

from django.shortcuts import render

from .forms import PatientPredictionForm
from ml.model_saving.model_predictor import ModelPredictor
from ml.logger import logger
from ml.exception import CustomException


FEATURE_COLUMNS = [
    "age", "bp", "sg", "al", "su",
    "rbc", "pc", "pcc", "ba",
    "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wc", "rc",
    "htn", "dm", "cad", "appet", "pe", "ane"
]


def home(request):

    form = PatientPredictionForm()
    results = None

    if request.method == "POST":

        form = PatientPredictionForm(request.POST)

        if form.is_valid():

            try:
                # Prepare patient input
                input_data = pd.DataFrame(
                    [form.cleaned_data]
                )

                # Keep the exact training feature order
                input_data = input_data[FEATURE_COLUMNS]

                # Convert empty values into missing values
                input_data = input_data.replace("", np.nan)

                # Run all 9 models
                predictor = ModelPredictor()

                results = []

                for model_name in predictor.model_files:

                    prediction = predictor.predict(
                        model_name,
                        input_data
                    )

                    results.append({
                        "model": model_name,
                        "prediction": prediction
                    })

                logger.info(
                    "All 9 model predictions completed successfully."
                )

            except Exception as e:
                logger.exception("Error during patient prediction.")
                raise CustomException(e, sys)

    return render(
        request,
        "predictor/home.html",
        {
            "form": form,
            "results": results
        }
    )
