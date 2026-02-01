import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
import os

class CarPricePredictor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.model = None
        self.pipeline = None
        
        # Ensure images directory exists
        if not os.path.exists('images'):
            os.makedirs('images')

    def load_data(self):
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data loaded. Shape: {self.df.shape}")
        return self.df

    def clean_data(self):
        print("Cleaning data...")
        # Backup original
        df = self.df.copy()
        
        # 1. Clean Year
        if df['year'].dtype == 'object':
            df = df[df['year'].str.isnumeric()]
            df['year'] = df['year'].astype(int)
        
        # 2. Clean Price
        if df['price'].dtype == 'object':
            df = df[df['price'] != "Ask For Price"]
            df['price'] = df['price'].str.replace(',', '').astype(int)
        
        # 3. Clean Kms Driven
        if df['kms_driven'].dtype == 'object':
            df['kms_driven'] = df['kms_driven'].str.split(' ').str.get(0).str.replace(',', '')
            df = df[df['kms_driven'].str.isnumeric()]
            df['kms_driven'] = df['kms_driven'].astype(int)
        
        # 4. Clean Fuel Type: Remove NaNs
        df = df[~df['fuel_type'].isna()]
        
        # 5. Clean Name: Keep first 3 words for better categorization
        # Check if name is object logic is simplified as it usually is object
        df['name'] = df['name'].str.split(' ').str.slice(0, 3).str.join(' ')
        
        # Reset index
        self.df = df.reset_index(drop=True)
        print(f"Data cleaned. Shape: {self.df.shape}")
        
    def feature_engineering(self):
        print("Feature engineering...")
        # Add Car Age (Assuming current year is 2026 based on metadata context, or use a fixed year like 2024/2025)
        # Using 2025 as a standard reference for 'current' for this dataset context
        current_year = 2025 
        self.df['car_age'] = current_year - self.df['year']
        
        # Company already exists, we will use it
        # We will use 'name', 'company', 'fuel_type', 'kms_driven', 'car_age' for prediction
        print("Features created.")

    def perform_eda(self):
        print("Performing EDA...")
        df = self.df
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        
        # 1. Price Distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(df['price'], kde=True, color='teal')
        plt.title('Price Distribution', fontsize=16)
        plt.xlabel('Price', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig('images/price_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Company vs Price
        plt.figure(figsize=(15, 8))
        order = df.groupby('company')['price'].median().sort_values(ascending=False).index
        sns.boxplot(x='company', y='price', data=df, order=order, palette='viridis')
        plt.xticks(rotation=45, ha='right')
        plt.title('Company vs Price', fontsize=16)
        plt.xlabel('Company', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.tight_layout()
        plt.savefig('images/company_vs_price.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Kms Driven vs Price
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x='kms_driven', y='price', data=df, hue='fuel_type', palette='deep', alpha=0.7)
        plt.title('Kilometers Driven vs Price', fontsize=16)
        plt.xlabel('Kilometers Driven', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig('images/kms_vs_price.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 4. Fuel Type vs Price
        plt.figure(figsize=(10, 6))
        sns.boxenplot(x='fuel_type', y='price', data=df, palette='Set2')
        plt.title('Fuel Type vs Price', fontsize=16)
        plt.xlabel('Fuel Type', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.savefig('images/fuel_vs_price.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 5. Car Age vs Price
        plt.figure(figsize=(10, 6))
        sns.regplot(x='car_age', y='price', data=df, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
        plt.title('Car Age vs Price', fontsize=16)
        plt.xlabel('Car Age (Years)', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.savefig('images/age_vs_price.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 6. Correlation Heatmap
        plt.figure(figsize=(10, 8))
        numeric_cols = ['year', 'price', 'kms_driven', 'car_age']
        corr = df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
        plt.title('Correlation Heatmap', fontsize=16)
        plt.savefig('images/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 7. Count of Cars by Company
        plt.figure(figsize=(15, 8))
        order = df['company'].value_counts().index
        sns.countplot(x='company', data=df, order=order, palette='magma')
        plt.xticks(rotation=45, ha='right')
        plt.title('Number of Cars per Company', fontsize=16)
        plt.xlabel('Company', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.tight_layout()
        plt.savefig('images/company_counts.png', dpi=300, bbox_inches='tight')
        plt.close()

        # --- NEW 10 PLOTS ---

        # 8. Price vs Year (Scatter)
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x='year', y='price', data=df, color='purple', alpha=0.6)
        plt.title('Price vs Year of Manufacture', fontsize=16)
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.savefig('images/price_vs_year.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 9. Average Price per Year (Line Plot)
        plt.figure(figsize=(10, 6))
        avg_price_year = df.groupby('year')['price'].mean().reset_index()
        sns.lineplot(x='year', y='price', data=avg_price_year, marker='o', color='green')
        plt.title('Average Price Trend over Years', fontsize=16)
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Average Price', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.savefig('images/avg_price_by_year.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 10. Kilometers Driven Distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(df['kms_driven'], kde=True, color='orange')
        plt.title('Distribution of Kilometers Driven', fontsize=16)
        plt.xlabel('Kilometers Driven', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.savefig('images/kms_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 11. Average Price by Fuel Type (Bar)
        plt.figure(figsize=(10, 6))
        sns.barplot(x='fuel_type', y='price', data=df, palette='cool', estimator='mean')
        plt.title('Average Price by Fuel Type', fontsize=16)
        plt.xlabel('Fuel Type', fontsize=12)
        plt.ylabel('Average Price', fontsize=12)
        plt.savefig('images/avg_price_by_fuel.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 12. Top 10 Most Expensive Cars
        plt.figure(figsize=(12, 8))
        top_10 = df.nlargest(10, 'price')
        sns.barplot(y='name', x='price', data=top_10, palette='Reds_r')
        plt.title('Top 10 Most Expensive Cars Listings', fontsize=16)
        plt.xlabel('Price', fontsize=12)
        plt.ylabel('Car Name', fontsize=12)
        plt.tight_layout()
        plt.savefig('images/top_10_expensive.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 13. Kms Driven vs Year (Hexbin for density)
        plt.figure(figsize=(10, 6))
        plt.hexbin(df['year'], df['kms_driven'], gridsize=20, cmap='Blues')
        cb = plt.colorbar(label='Count')
        plt.title('Density of Kms Driven vs Year', fontsize=16)
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Kilometers Driven', fontsize=12)
        plt.savefig('images/kms_vs_year_density.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 14. Violin Plot of Price by Fuel Type
        plt.figure(figsize=(10, 6))
        sns.violinplot(x='fuel_type', y='price', data=df, palette='muted')
        plt.title('Price Distribution Density by Fuel Type', fontsize=16)
        plt.xlabel('Fuel Type', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.savefig('images/price_by_fuel_violin.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 15. Kms Driven by Fuel Type (Boxplot)
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='fuel_type', y='kms_driven', data=df, palette='Pastel1')
        plt.title('Kilometers Driven Distribution by Fuel Type', fontsize=16)
        plt.xlabel('Fuel Type', fontsize=12)
        plt.ylabel('Kilometers Driven', fontsize=12)
        plt.savefig('images/kms_by_fuel_boxplot.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 16. Average Price by Company (Bar)
        plt.figure(figsize=(15, 8))
        avg_price_company = df.groupby('company')['price'].mean().sort_values(ascending=False).index
        sns.barplot(x='company', y='price', data=df, order=avg_price_company, palette='Spectral', estimator='mean')
        plt.xticks(rotation=45, ha='right')
        plt.title('Average Price by Company', fontsize=16)
        plt.xlabel('Company', fontsize=12)
        plt.ylabel('Average Price', fontsize=12)
        plt.tight_layout()
        plt.savefig('images/avg_price_by_company.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 17. Pairplot of Key Metrics
        # Pairplot saves usually as a grid, we need to handle it slightly differently as it returns a Grid object
        plt.figure(figsize=(12, 10))
        pair_plot = sns.pairplot(df[['price', 'kms_driven', 'car_age', 'year']], diag_kind='kde', corner=True)
        pair_plot.fig.suptitle('Pairplot of Numeric Features', fontsize=16, y=1.02)
        pair_plot.savefig('images/pairplot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("EDA plots saved in 'images/' directory.")

    def train_models(self):
        print("Training models...")
        X = self.df[['name', 'company', 'kms_driven', 'fuel_type', 'car_age']]
        y = self.df['price']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Preprocessing pipeline
        # OneHotEncode categorical features
        # Scale numeric features? Tree models don't barely need it, but Linear Regression does.
        # However, ColumnTransformer handles this nicely.
        
        ohe = OneHotEncoder()
        ohe.fit(X[['name', 'company', 'fuel_type']])
        
        transform = ColumnTransformer(transformers=[
            ('ohe', OneHotEncoder(categories=ohe.categories_, drop='first', sparse_output=False, handle_unknown='ignore'), ['name', 'company', 'fuel_type'])
        ], remainder='passthrough')
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            pipe = Pipeline([
                ('transformer', transform),
                ('model', model)
            ])
            
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            results[name] = {'R2': r2, 'MAE': mae, 'Pipeline': pipe}
            print(f"{name} - R2: {r2:.4f}, MAE: {mae:.2f}")
            
        # Select best model based on R2
        best_model_name = max(results, key=lambda x: results[x]['R2'])
        self.model = results[best_model_name]['Pipeline']
        print(f"Best model selected: {best_model_name}")
        
        return results

    def save_model(self):
        print("Saving model...")
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        print("Model saved as 'best_model.pkl'.")
        
        # Also save the cleaned data for reference
        self.df.to_csv('cleaned_car_data.csv', index=False)
        print("Cleaned data saved as 'cleaned_car_data.csv'.")

    def predict_price(self, company, name, year, kms_driven, fuel_type):
        # Helper for single prediction
        current_year = 2025
        car_age = current_year - year
        
        input_data = pd.DataFrame([[name, company, kms_driven, fuel_type, car_age]], 
                                  columns=['name', 'company', 'kms_driven', 'fuel_type', 'car_age'])
        
        prediction = self.model.predict(input_data)
        return prediction[0]

if __name__ == "__main__":
    predictor = CarPricePredictor('Quikr Cars Cleaned Dataset.csv')
    predictor.load_data()
    predictor.clean_data()
    predictor.feature_engineering()
    predictor.perform_eda()
    predictor.train_models()
    predictor.save_model()
    
    # Test Prediction
    print("\nTest Prediction:")
    # Sample: Maruti Suzuki Swift, 2019, Petrol
    # Note: 'name' format in dataset is usually "Company Model Variant"
    # We simplified name to first 3 words in cleaning.
    # Let's check a name that likely exists or similar.
    try:
        sample_price = predictor.predict_price(
            company='Maruti', 
            name='Maruti Suzuki Swift', 
            year=2019, 
            kms_driven=30000, 
            fuel_type='Petrol'
        )
        print(f"Predicted price for Maruti Suzuki Swift (2019): ₹{sample_price:,.2f}")
    except Exception as e:
        print(f"Prediction test failed (might be due to unseen category in OHE issues if not handled): {e}")
