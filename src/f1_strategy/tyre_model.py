import joblib
import pandas as pd

from .config import PROJECT_ROOT


class TyrePerformanceModel:

    def __init__(self, model_type="xgboost"):

        artifact = joblib.load(
            PROJECT_ROOT
            / "models"
            / "tyre_degradation_model.joblib"
        )

        if model_type not in ["xgboost", "ridge"]:
            raise ValueError("Unsupported model type")

        self.model = (
            artifact["ridge_model"]
            if model_type == "ridge"
            else artifact["model"]
        )

        self.model_type = model_type
        self.features = artifact["features"]
        self.error_margin = artifact["error_margin"]
        self.age_ranges = artifact["age_ranges"]

    def prepare_features(self, inputs):

        data = inputs.copy()

        age = data["tyre_age"]
        compound = data["compound"].upper()

        if compound not in ["SOFT", "MEDIUM", "HARD"]:
            raise ValueError("Invalid tyre compound")

        if age < 0:
            raise ValueError("Invalid tyre age")

        data["compound"] = compound
        data["tyre_age_squared"] = age ** 2

        for tyre in ["SOFT", "MEDIUM", "HARD"]:

            name = tyre.lower()

            data[f"{name}_age"] = (
                age if tyre == compound else 0
            )

            data[f"{name}_age_squared"] = (
                age ** 2 if tyre == compound else 0
            )

        return pd.DataFrame([data])[self.features]

    def predict(self, inputs):

        features = self.prepare_features(inputs)

        prediction = float(
            self.model.predict(features)[0]
        )

        key = (
            inputs["circuit"],
            inputs["compound"].upper()
        )

        supported = False

        if key in self.age_ranges.index:

            limits = self.age_ranges.loc[key]

            supported = bool(
                limits["min"]
                <= inputs["tyre_age"]
                <= limits["max"]
            )

        result = {
            "predicted_lap_time": prediction,
            "within_observed_age_range": supported
        }

        if self.model_type == "xgboost":

            result["lower_bound"] = (
                prediction - self.error_margin
            )

            result["upper_bound"] = (
                prediction + self.error_margin
            )

        return result