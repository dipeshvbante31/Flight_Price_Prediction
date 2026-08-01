import os 
import sys
import dill
import joblib


from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score
from src.exception import CustomException
from src.logger import logging

def save_object(file_path,obj):
    # logging.info("saving an ibject model and pre processor")

    try:

        dir_path=os.path.dirname(file_path)

        os.makedirs(dir_path,exist_ok=True)

        with open(file_path,"wb") as file_obj:
            dill.dump(obj,file_obj)
                
    except Exception as e:
        raise CustomException(e,sys)



def load_object(file_path):

    # logging.info("function to load an created file ")

    try:
        with open(file_path,"rb") as file_object:
            return dill.load(file_object)
        
    except Exception as e:
        raise CustomException(e,sys)


from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score
from src.exception import CustomException
import sys


def evaluate_models(x_train, y_train, x_test, y_test, models, param):

    try:
        report = {}

        for model_name, model in models.items():

            para = param[model_name]

            # Hyperparameter tuning
            gs = GridSearchCV(
                estimator=model,
                param_grid=para,
                cv=3,
                scoring="r2",
                n_jobs=-1
            )

            gs.fit(x_train, y_train)

            # Set best parameters
            model.set_params(**gs.best_params_)

            # Train model
            model.fit(x_train, y_train)

            # Predictions
            y_train_pred = model.predict(x_train)
            y_test_pred = model.predict(x_test)

            # Calculate R2 scores
            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)

            # Store only the test R2 score
            report[model_name] = test_model_score

            # Printing results
            print(f"{model_name}")
            print("Best Parameters :", gs.best_params_)
            print("Train R2 Score :", train_model_score)
            print("Test R2 Score  :", test_model_score)
            print("=" * 60)

        return report

    except Exception as e:
        raise CustomException(e, sys)