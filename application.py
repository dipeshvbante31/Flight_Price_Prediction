from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline


application = Flask(__name__)
app = application


# Home page
@app.route('/')
def index():
    return render_template('index.html')


# Prediction page
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'GET':
        return render_template('home.html')

    else:

        data = CustomData(
            Total_Stops=int(request.form.get('Total_Stops')),
            Date=int(request.form.get('Date')),
            Month=int(request.form.get('Month')),
            Year=int(request.form.get('Year')),
            Dep_hours=int(request.form.get('Dep_hours')),
            Dep_min=int(request.form.get('Dep_min')),
            Arrival_hours=int(request.form.get('Arrival_hours')),
            Arrival_min=int(request.form.get('Arrival_min')),
            Duration_hours=int(request.form.get('Duration_hours')),
            Duration_min=int(request.form.get('Duration_min')),
            Airline=request.form.get('Airline'),
            Source=request.form.get('Source'),
            Destination=request.form.get('Destination'),
        )

        # Convert user input into a DataFrame
        pred_df = data.get_data_as_data_frame()

        print(pred_df)

        # Load model and predict
        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)

        return render_template(
            'home.html',
            results=round(float(results[0]),2)
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)