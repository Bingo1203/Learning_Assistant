from flask import Flask, render_template, request, redirect, url_for, session
import pickle
import numpy as np

app = Flask(__name__)
# Needed for session usage
app.secret_key = "SOME_RANDOM_SECRET_KEY"

# Load vectorizer + model (from your existing NLP approach)
with open("model.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

# 6 main topics data
TOPICS = [
    {
        "sr": 1,
        "title": "Introduction to Python & Data Manipulation",
        "details": [
            "Introduction to Data Science and its applications",
            "Setting up Python environment (Anaconda, Jupyter)",
            "Python basics: data types, operators, control structures",
            "Intro to NumPy for numerical analysis",
            "Intro to pandas for data manipulation"
        ]
    },
    {
        "sr": 2,
        "title": "Data Visualization & Exploratory Data Analysis (EDA)",
        "details": [
            "Recap of pandas: data loading, filtering, aggregation",
            "Introduction to Matplotlib & Seaborn for data visualization",
            "Line plots, scatter plots, histograms, bar charts",
            "EDA techniques: summary stats, distributions, correlations"
        ]
    },
    {
        "sr": 3,
        "title": "Machine Learning Basics",
        "details": [
            "Supervised vs. unsupervised learning",
            "Intro to scikit-learn: regression & classification",
            "Linear Regression, Logistic Regression",
            "Hands-on: building a simple Linear Regression model"
        ]
    },
    {
        "sr": 4,
        "title": "Advanced ML & Model Evaluation",
        "details": [
            "Decision Trees & Random Forests",
            "Evaluation metrics: Accuracy, Precision, Recall, F1-score",
            "Unsupervised: K-Means Clustering",
            "Hyperparameter tuning: Grid Search, Cross Validation"
        ]
    },
    {
        "sr": 5,
        "title": "Deep Learning",
        "details": [
            "Intro to Neural Networks & TensorFlow/Keras",
            "Building simple MLP models",
            "CNNs & RNNs basics",
            "Hands-on: building a digit classification model (MNIST)"
        ]
    },
    {
        "sr": 6,
        "title": "Model Deployment (CI/CD)",
        "details": [
            "Deploying models with Flask or FastAPI",
            "Docker containers",
            "CI/CD pipelines",
            "Deploying to a cloud platform like Heroku"
        ]
    }
]

# 10 sample questions
QUESTIONS = [
    "1. What is the difference between a list and a tuple in Python?",
    "2. How do you handle missing values in a pandas DataFrame?",
    "3. What is the difference between supervised and unsupervised learning?",
    "4. Explain the concept of overfitting in machine learning.",
    "5. How does a decision tree choose its splits?",
    "6. What is the purpose of a validation set in ML?",
    "7. How do you visualize correlations using Seaborn?",
    "8. What is a convolutional neural network (CNN)?",
    "9. How would you deploy a model to Heroku using Docker?",
    "10. Explain the difference between precision and recall."
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/topics")
def topics():
    return render_template("topics.html", topics=TOPICS)

@app.route("/questions", methods=["GET", "POST"])
def questions():
    # If user has no session progress yet, set it to 0
    if 'progress' not in session:
        session['progress'] = 0

    if request.method == "POST":
        question_idx = int(request.form["question_idx"])
        user_answer = request.form["answer"]

        X_in = vectorizer.transform([user_answer])
        predicted_label = model.predict(X_in)[0]
        prediction_str = f"Predicted label: {predicted_label}"

        # Increase progress automatically by 10 each time (capped at 100)
        session['progress'] = min(session['progress'] + 10, 100)

        return render_template(
            "predict_result.html",
            question=QUESTIONS[question_idx],
            user_answer=user_answer,
            prediction=prediction_str,
            progress=session['progress']  # pass progress to template
        )
    else:
        return render_template("questions.html", questions=QUESTIONS)

@app.route("/progress", methods=["GET", "POST"])
def progress():
    # If user has no session progress yet, set it to 0
    if 'progress' not in session:
        session['progress'] = 0

    current_progress = session['progress']

    if request.method == "POST":
        new_progress = min(current_progress + 10, 100)
        session['progress'] = new_progress
        return redirect(url_for("progress"))

    return render_template("progress.html", progress=current_progress)

if __name__ == "__main__":
    app.run(debug=True)
