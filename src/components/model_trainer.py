import os
import sys
from dataclasses import dataclass

from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from src.utils import save_object, evaluate_models
from src.logger import logging
from src.exception import CustomException


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifact", "model.pkl")


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_arr, test_arr):

        try:
            logging.info("Splitting training and testing arrays")

            # Split features and target
            x_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]

            x_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]

            # Models
            models = {

                "Linear Regression": LinearRegression(),

                "Random Forest":
                RandomForestRegressor(),

                "Decision Tree":
                DecisionTreeRegressor(),

                "Gradient Boosting":
                GradientBoostingRegressor(),

                "KNN":
                KNeighborsRegressor(),

                "XGBoost":
                XGBRegressor(),

                "CatBoost":
                CatBoostRegressor(verbose=False),

                "AdaBoost":
                AdaBoostRegressor(),

            }

            # Hyperparameters
            params = {

                "Linear Regression": {
                    "fit_intercept": [True, False]
                },

                "Random Forest": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [5, 10, 20]
                },

                "Decision Tree": {
                    "max_depth": [5, 10, 15]
                },

                "Gradient Boosting": {
                    "learning_rate": [0.01, 0.1],
                    "n_estimators": [100, 200]
                },

                "KNN": {
                    "n_neighbors": [3, 5, 7]
                },

                "XGBoost": {
                    "learning_rate": [0.01, 0.1],
                    "n_estimators": [100, 200]
                },

                "CatBoost": {
                    "depth": [4, 6, 8],
                    "iterations": [100, 200]
                },

                "AdaBoost": {
                    "n_estimators": [50, 100],
                    "learning_rate": [0.01, 0.1]
                },

            }

            # Train and evaluate all models
            model_report = evaluate_models(
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                models=models,
                param=params
            )

            # Best model score
            best_model_score = max(model_report.values())

            # Best model name
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]

            # Best model object
            best_model = models[best_model_name]

            print("\nBest Model :", best_model_name)
            print("Best Test R2 Score :", best_model_score)

            # Threshold
            if best_model_score < 0.60:
                raise CustomException(
                    "No suitable model found.",
                    sys
                )

            logging.info(
                f"Best model found : {best_model_name}"
            )

            # Fit the best model once more
            best_model.fit(x_train, y_train)

            # Save model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            # Final prediction
            predicted = best_model.predict(x_test)

            r2_square = r2_score(
                y_test,
                predicted
            )

            return r2_square

        except Exception as e:
            raise CustomException(e, sys)