import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 100 text samples (X), each mapped to a label (y).
# We have 10 categories (labels), each with 10 samples.

X = [
    # 1. python basics (10 lines)
    "How do I define a function in Python?",
    "What's the difference between a list and a dictionary in Python?",
    "How do you iterate over a range in Python?",
    "What are Python modules and packages?",
    "Explain the concept of Python decorators.",
    "How do you handle exceptions in Python?",
    "What is the Python Global Interpreter Lock?",
    "How do you read and write files in Python?",
    "What are lambda functions in Python?",
    "Explain the difference between Python 2 and Python 3.",

    # 2. data cleaning (10 lines)
    "How do you drop missing values in pandas?",
    "What is data wrangling?",
    "How do you remove duplicates in a DataFrame?",
    "Explain data normalization vs standardization.",
    "What are outliers and how do you handle them?",
    "How do you merge two DataFrames in pandas?",
    "What is data imputation?",
    "How do you rename columns in pandas?",
    "What is data type conversion in Python?",
    "How do you handle date-time data in pandas?",

    # 3. data visualization (10 lines)
    "How do you create a bar chart in matplotlib?",
    "What is a histogram and when to use it?",
    "Explain the concept of heatmaps in seaborn.",
    "How do you create subplots in matplotlib?",
    "What is a box plot and how is it useful?",
    "How do you customize plot titles and labels in matplotlib?",
    "What is a pair plot in seaborn?",
    "How do you plot a scatter plot in matplotlib?",
    "Explain the difference between line plot and area plot.",
    "How do you display correlation with a heatmap?",

    # 4. ml concept (10 lines)
    "What is supervised learning vs unsupervised learning?",
    "Explain the concept of overfitting in machine learning.",
    "What is a feature in ML?",
    "How do you split data into training and testing sets?",
    "Explain cross-validation and why it is important.",
    "What is hyperparameter tuning?",
    "What is a baseline model in ML?",
    "Explain the bias-variance tradeoff.",
    "What is the difference between parametric and non-parametric models?",
    "What is a pipeline in scikit-learn?",

    # 5. ml algorithm (10 lines)
    "How does a decision tree choose its splits?",
    "Explain the workings of a random forest.",
    "What is gradient boosting?",
    "How does k-means clustering work?",
    "What is logistic regression used for?",
    "Explain naive Bayes classification.",
    "What is a support vector machine?",
    "How does the k-nearest neighbors algorithm work?",
    "Explain principal component analysis.",
    "What is ensemble learning in ML?",

    # 6. deep learning 
    "What is a convolutional neural network?",
    "Explain the concept of pooling in CNNs.",
    "What is a recurrent neural network?",
    "Explain the LSTM architecture.",
    "What is a transformer model in deep learning?",
    "How do you train a neural network with backpropagation?",
    "Explain dropout and why it is used.",
    "What is the role of activation functions in neural networks?",
    "Explain batch normalization in deep learning.",
    "What is the difference between PyTorch and TensorFlow?",

    # 7. deployment 
    "How do you build a REST API with Flask?",
    "What is Docker and why is it useful?",
    "How do you deploy a model on Heroku?",
    "Explain container orchestration with Kubernetes.",
    "What is CI/CD in software development?",
    "How do you use Gunicorn to run a Flask app?",
    "Explain how to create a Dockerfile for a Python project.",
    "What is serverless computing?",
    "How do you version models for deployment?",
    "Explain the concept of MLOps.",

    # 8. evaluation metric 
    "What is precision and recall?",
    "Explain the F1-score.",
    "What is ROC-AUC in binary classification?",
    "How do you evaluate a regression model's performance?",
    "Explain confusion matrix in classification.",
    "What is accuracy vs balanced accuracy?",
    "How do you measure the performance of a clustering algorithm?",
    "What is macro vs micro averaging in multi-class classification?",
    "Explain the mean absolute error.",
    "What is R-squared in regression?",

    # 9. advanced python
    "Explain list comprehensions in Python.",
    "What are generators and iterators in Python?",
    "How do you create and use virtual environments in Python?",
    "What is multiprocessing in Python?",
    "Explain threading vs multiprocessing.",
    "What is async/await in Python?",
    "Explain the concept of metaclasses in Python.",
    "How do you handle logging in Python?",
    "What is the pathlib module?",
    "Explain how to profile Python code for performance.",

    # 10. big data 
    "What is Apache Spark?",
    "How do you handle large datasets with Dask?",
    "Explain the concept of Hadoop MapReduce.",
    "What is a distributed file system?",
    "How do you process streaming data in Spark?",
    "What is Apache Kafka used for?",
    "Explain the difference between batch and streaming data processing.",
    "How do you scale machine learning with Spark MLlib?",
    "What is Hive and how does it relate to Hadoop?",
    "Explain how to use PySpark DataFrames."
]

# Labels (y): 10 categories, each repeated 10 times 
y = (
    ["python basics"] * 10 +
    ["data cleaning"] * 10 +
    ["data visualization"] * 10 +
    ["ml concept"] * 10 +
    ["ml algorithm"] * 10 +
    ["deep learning"] * 10 +
    ["deployment"] * 10 +
    ["evaluation metric"] * 10 +
    ["advanced python"] * 10 +
    ["big data"] * 10
)

# 1) Vectorize the text data
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# 2) Train a simple classification model
model = LogisticRegression()
model.fit(X_vec, y)

# 3) Save BOTH vectorizer and model
with open("model.pkl", "wb") as f:
    pickle.dump((vectorizer, model), f)

print("Model trained with 100 samples and saved to model.pkl")
