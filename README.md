# Second Hand Car Price Prediction

## Objective

This project implements a machine learning pipeline to predict the resale price of second-hand cars in India. It includes data cleaning, feature engineering, exploratory data analysis (EDA), and model training using various regression algorithms.

## Dataset

The dataset used comes from Quikr and contains information about used cars, including:

- Name
- Company
- Year
- Price (Target)
- Kilometers Driven
- Fuel Type

## Exploratory Data Analysis

Key insights from the data:

### 1. Price Distribution & Usage

<p align="center">
  <img src="images/price_distribution.png" width="45%" title="Price Distribution">
  <img src="images/kms_distribution.png" width="45%" title="Kilometers Distribution">
</p>

### 2. Trends Over Time

<p align="center">
  <img src="images/price_vs_year.png" width="45%" title="Price vs Year">
  <img src="images/avg_price_by_year.png" width="45%" title="Avg Price Trend">
</p>
<p align="center">
  <img src="images/age_vs_price.png" width="45%" title="Age vs Price">
  <img src="images/kms_vs_year_density.png" width="45%" title="Kms vs Year Density">
</p>

### 3. Company Insights

<p align="center">
  <img src="images/company_counts.png" width="45%" title="Car Counts">
  <img src="images/avg_price_by_company.png" width="45%" title="Avg Price by Company">
</p>
<p align="center">
  <img src="images/company_vs_price.png" width="90%" title="Company Price Distribution">
</p>
<p align="center">
  <img src="images/top_10_expensive.png" width="90%" title="Top 10 Expensive Cars">
</p>

### 4. Fuel & Usage Analysis

<p align="center">
  <img src="images/avg_price_by_fuel.png" width="45%" title="Avg Price by Fuel">
  <img src="images/fuel_vs_price.png" width="45%" title="Price Distribution by Fuel">
</p>
<p align="center">
  <img src="images/price_by_fuel_violin.png" width="45%" title="Price Density by Fuel">
  <img src="images/kms_by_fuel_boxplot.png" width="45%" title="Kms by Fuel">
</p>

### 5. Correlations & Multispectral

<p align="center">
  <img src="images/correlation_heatmap.png" width="45%" title="Correlation Heatmap">
  <img src="images/kms_vs_price.png" width="45%" title="Kms vs Price (Fuel Hue)">
</p>

### 6. Pairplot Overview

<p align="center">
  <img src="images/pairplot.png" width="90%" title="Pairplot">
</p>

## Model Performance

The following models were trained and evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The best performing model was selected based on R2 Score and saved as `best_model.pkl`.

## Usage

### 1. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 2. Run the Pipeline

To clean data, train models, and save the best one:

```bash
python car_price_prediction.py
```

### 3. Prediction

The script includes a `predict_price` function. You can modify the `__main__` block in `car_price_prediction.py` to test different inputs.

```python
# Example Usage
predictor = CarPricePredictor('Quikr Cars Cleaned Dataset.csv')
# ... load and train ...
price = predictor.predict_price(
    company='Maruti',
    name='Maruti Suzuki Swift',
    year=2019,
    kms_driven=30000,
    fuel_type='Petrol'
)
print(price)
```

## GitHub

Project files are ready. Please push this directory to your repository:
[https://github.com/vrajeshchary](https://github.com/vrajeshchary)
