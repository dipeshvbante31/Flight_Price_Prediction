from src.pipeline.predict_pipeline import PredictPipeline, CustomData

data = CustomData(
    Total_Stops=1,
    Date=15,
    Month=6,
    Year=2019,
    Dep_hours=10,
    Dep_min=30,
    Arrival_hours=12,
    Arrival_min=45,
    Duration_hours=2,
    Duration_min=15,
    Airline="IndiGo",
    Source="Delhi",
    Destination="Cochin"
)

pred_df = data.get_data_as_data_frame()

print(pred_df)

predict_pipeline = PredictPipeline()

prediction = predict_pipeline.predict(pred_df)

print("Predicted Flight Price:", prediction)