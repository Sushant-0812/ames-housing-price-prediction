Ames Housing Price Prediction 🏡📊

An end-to-end supervised machine learning regression project built in Python using Pandas and Scikit-Learn to predict residential property sale prices for the Kaggle Housing Prices Competition.

📌 Project Overview

The goal of this project is to predict the final sale price (SalePrice) of homes in Ames, Iowa, using structural and property attributes from the Ames Housing dataset. Rather than relying on a single unvalidated model, this workflow demonstrates iterative model improvement—moving from a baseline Decision Tree to a tuned tree, and finally to an ensemble Random Forest Regressor.

🛠️ Tech Stack

• Language: Python 3
• Data Manipulation: Pandas
• Machine Learning & Evaluation: Scikit-Learn (DecisionTreeRegressor, RandomForestRegressor, train_test_split, mean_absolute_error)
• Environment: Kaggle Notebooks / Jupyter Notebook

🔍 Methodology & Workflow

1. Exploratory Data Analysis & Feature Selection
	• Inspected summary statistics and distributions across 79 explanatory variables in train.csv.
	• Selected 7 core numeric features capturing lot size, home age, square footage, and room counts:
['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
2. Model Validation (train_test_split)
	• Identified near-zero in-sample error on an unvalidated Decision Tree (a classic sign of overfitting).
	• Split the dataset into training and validation sets (random_state=1) to measure true out-of-sample performance using Mean Absolute Error (MAE).
3. Hyperparameter Tuning (max_leaf_nodes)
	• Evaluated candidate tree depths ([5, 25, 50, 100, 250, 500]) to balance underfitting and overfitting.
	• Found the optimal complexity at max_leaf_nodes=100, lowering validation error compared to the default unconstrained tree.
4. Ensemble Modeling (RandomForestRegressor)
	• Replaced the single decision tree with an ensemble Random Forest Regressor (random_state=1), averaging predictions across multiple trees to reduce variance and improve accuracy without manual depth tuning.
5. Full-Data Training & Competition Submission
	• Retrained the final RandomForestRegressor on 100% of the training dataset (X, y) and generated test set predictions saved to submission.csv.

📈 Model Performance Comparison


Model	Validation MAE ($)	Key Takeaway
Baseline Decision Tree (Default)
	~$29,653	Overfits training data; high out-of-sample error
Tuned Decision Tree (max_leaf_nodes=100)
	~$27,283	Reduces overfitting via depth constraint
Random Forest Regressor (random_state=1)
	~$21,857	~26% MAE reduction over baseline tree


🚀 Future Improvements

• Handle Missing Values: Incorporate imputation (SimpleImputer) to unlock additional numeric features with missing entries.
• Categorical Encoding: Apply One-Hot Encoding / Ordinal Encoding to include high-signal categorical features (e.g., Neighborhood, OverallQual, KitchenQual).
• Gradient Boosting: Experiment with XGBoost and LightGBM alongside cross-validation to push leaderboard accuracy further.

🔗 Links & Credentials

• Public Kaggle Notebook: https://www.kaggle.com/code/sushantterdal/exercise-machine-learning-competitions
• Certification: Kaggle Intro to Machine Learning Course Completion (December 2026)
