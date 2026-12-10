# Car Fuel Economy and Efficiency Prediction

## Project Overview
This project applies machine learning techniques to analyse and predict vehicle fuel economy using the Auto MPG dataset.

## Objectives
- Explore and analyse vehicle fuel economy data.
- Predict vehicle MPG using Linear Regression.
- Classify vehicles using a Decision Tree Classifier.
- Group similar vehicles using K-Means Clustering.
- Deploy the trained models using Streamlit.

## Dataset
- Dataset: Auto MPG
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/9/auto+mpg)
- Records: 398
- Original columns: 9

## Machine Learning Algorithms
1. Linear Regression
2. Decision Tree Classifier
3. K-Means Clustering

## Evaluation Results
| Model | Metric | Result |
|---|---|---:|
| Linear Regression | R² | 0.848 |
| Linear Regression | MAE | 2.255 |
| Linear Regression | MSE | 8.198 |
| Linear Regression | RMSE | 2.863 |
| Decision Tree Classifier | Accuracy | 78.7% |
| K-Means | Silhouette Score | 0.44 |

## Technologies and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Running the Application

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Author
Machine Learning Basics – DAI022

## Project Status
Completed academic machine learning project.