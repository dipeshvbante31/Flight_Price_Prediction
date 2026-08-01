import sys
import os
import pandas as pd 
from src.exception import CustomException
from src.utils import load_object

class PredictPipeline:

    def __init__(self):
        pass

    def predict(self, features):
        try:

            model_path = os.path.join("artifact", "model.pkl")
            preprocessor_path = os.path.join("artifact", "preprocessor.pkl")

            model = load_object(model_path)
            preprocessor = load_object(preprocessor_path)

            data_scaled = preprocessor.transform(features)

            prediction = model.predict(data_scaled)

            return prediction

        except Exception as e:
            raise CustomException(e, sys)
        
class CustomData:
    def __init__(
        self,
        Total_Stops,
        Date,
        Month,
        Year,
        Dep_hours,
        Dep_min,
        Arrival_hours,
        Arrival_min,
        Duration_hours, 
        Duration_min,
        Airline, 
        Source,
        Destination
    ):
        self.Total_Stops= Total_Stops
        self.Date=Date
        self.Month=Month
        self.Year=Year
        self.Dep_hours=Dep_hours
        self.Dep_min=Dep_min
        self.Arrival_hours=Arrival_hours
        self.Arrival_min=Arrival_min
        self.Duration_hours=Duration_hours
        self.Duration_min=Duration_min
        self.Airline=Airline
        self.Source=Source
        self.Destination=Destination
        


    def get_data_as_data_frame(self):

        try:
            custom_data_input_dict = {

                "Total_Stops":[self.Total_Stops],
                "Date":[self.Date],
                "Month":[self.Month],
                "Year":[self.Year],
                "Dep_hours":[self.Dep_hours],
                "Dep_min":[self.Dep_min],
                "Arrival_hours":[self.Arrival_hours],
                "Arrival_min":[self.Arrival_min],
                "Duration_hours":[self.Duration_hours],
                "Duration_min":[self.Duration_min],
                "Airline":[self.Airline],
                "Source":[self.Source],
                "Destination":[self.Destination]

            }

            return pd.DataFrame(custom_data_input_dict)
        
        except Exception as e:
            raise CustomException(e,sys)
            
