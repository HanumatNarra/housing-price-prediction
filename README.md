# California Housing Price Prediction

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Predicting California median house values using the classic California Housing dataset. Seven regression models compared, with feature engineering, outlier treatment, hyperparameter tuning, and a final tuned Random Forest achieving **R² = 0.807**.

---

## Dataset

California Housing dataset — block-group level data including median income, house age, average rooms, average bedrooms, population, average occupancy, latitude, and longitude. Target variable: median house value.

---

## Approach

### 1. Exploratory Data Analysis
- Distribution analysis — MedInc and AveRooms are right-skewed
- Scatter plots — median income shows the strongest positive correlation with house value (r = 0.69)
- Correlation matrix — AveRooms (0.15), HouseAge weakly correlated

### 2. Outlier Treatment
- Box plot analysis across all features
- Log transformation applied to AveRooms and AveBedrms to reduce skew

### 3. Feature Engineering
Two new interaction features created:
- `Income_x_Rooms` — median income × log(AveRooms), captures combined effect of earnings and house size
- `Rooms_per_Occupant` — AveRooms / AveOccupancy, captures living space per person

### 4. Models Compared
Seven models evaluated via cross-validation before tuning:

| Model | CV RMSE |
|---|---|
| Linear Regression | 0.679 |
| Ridge Regression | 0.679 |
| Polynomial Regression | 1.159 |
| Lasso Regression | 1.157 |
| Elastic Net | 1.021 |
| **Random Forest** | **0.522** |
| Gradient Boosting | 0.535 |

### 5. Hyperparameter Tuning
Top 3 models tuned — Random Forest, Gradient Boosting, and Polynomial Ridge.

### 6. Final Model

**Tuned Random Forest — Test Set Performance:**

| Metric | Score |
|---|---|
| R² | **0.807** |
| RMSE | 0.507 |
| MAE | 0.330 |
| MAPE | 19.04% |

---

## Key Findings

Random Forest consistently outperformed linear models, both before and after tuning. The interaction feature `Income_x_Rooms` improved predictive power — capturing that a high-income household in a large house is a stronger price signal than either feature alone.

Polynomial and Gradient Boosting performed worse after tuning than before, suggesting overfitting during the grid search. The final Random Forest generalized well with an R² of 0.807 on held-out test data.

---

## Tech Stack

- **Python** — pandas, numpy, scikit-learn
- **Visualization** — matplotlib, seaborn
- **Models** — LinearRegression, Ridge, Lasso, ElasticNet, PolynomialFeatures, RandomForestRegressor, GradientBoostingRegressor
- **Tuning** — GridSearchCV

---

## Running the Notebook

```bash
git clone https://github.com/HanumatNarra/housing-price-prediction.git
cd housing-price-prediction

pip install pandas numpy scikit-learn matplotlib seaborn

jupyter notebook HousingPricePrediction.ipynb
```

The dataset is loaded directly via scikit-learn's `fetch_california_housing()` — no separate download needed.

---

## License

MIT
