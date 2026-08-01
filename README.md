# ✈️ Flight Price Prediction using Machine Learning

A production-ready Machine Learning web application built using Flask that predicts airline ticket prices based on flight details.

---

# Features

- Predict Flight Ticket Price
- Data Preprocessing Pipeline
- Feature Engineering
- Automatic Model Selection
- GridSearchCV Hyperparameter Tuning
- Flask Web Application
- Professional UI
- Production Ready Structure

---

# Tech Stack

Python

Flask

Scikit-Learn

CatBoost

XGBoost

Pandas

NumPy

HTML

CSS

---

# Dataset Features

Airline

Source

Destination

Total Stops

Journey Date

Journey Month

Journey Year

Departure Hour

Departure Minute

Arrival Hour

Arrival Minute

Duration Hour

Duration Minute

Target

Price

---

# Project Structure

```
Flight_Price_Prediction_Project
│
├── artifact
├── notebook
├── src
├── templates
├── static
├── logs
│
├── app.py
├── application.py
├── requirements.txt
├── setup.py
├── README.md
```

---

# Installation

Clone Repository

```bash
git clone https://github.com/yourusername/Flight_Price_Prediction_Project.git
```

Go inside folder

```bash
cd Flight_Price_Prediction_Project
```

Create Virtual Environment

```bash
python -m venv venv
```

Activate

Windows

```bash
venv\Scripts\activate
```

Linux

```bash
source venv/bin/activate
```

Install Requirements

```bash
pip install -r requirements.txt
```

---

# Run Application

```bash
python app.py
```

Open Browser

```
http://127.0.0.1:5000
```

---

# Model Training

Run

```bash
python -m src.components.data_ingestion
```

This will automatically

- Split Dataset
- Transform Data
- Train Multiple Models
- Select Best Model
- Save

```
artifact/model.pkl
artifact/preprocessor.pkl
```

---

# Algorithms Used

- Linear Regression
- Random Forest
- Decision Tree
- Gradient Boosting
- AdaBoost
- XGBoost
- CatBoost
- KNN Regressor

---

# Future Improvements

Live Flight APIs

Current Ticket Prices

Flight Delay Prediction

Weather Integration

User Login

Booking Recommendation

Cloud Deployment

Docker

CI/CD

---

# Author

Dipesh Vishnu Bante

B.Tech Computer Science Engineering

Aspiring Data Scientist