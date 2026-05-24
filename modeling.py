import pandas as pd
import numpy as np
import os
import json
import joblib
import scipy.stats as stats
import numpy.linalg as la

from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS
import statsmodels.api as sm

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import warnings
warnings.filterwarnings('ignore')

def hausman_test(fe_res, re_res):
    """
    Perform Hausman test for Fixed Effects vs Random Effects.
    Returns Hausman statistic and p-value.
    Null hypothesis: Random effects is consistent and efficient.
    Alternative hypothesis: Random effects is inconsistent (use Fixed Effects).
    """
    b_fe = fe_res.params
    b_re = re_res.params
    v_fe = fe_res.cov
    v_re = re_res.cov
    
    df = len(b_fe)
    diff = b_fe - b_re
    v_diff = v_fe - v_re
    
    try:
        hausman_stat = diff.dot(la.inv(v_diff)).dot(diff)
        p_value = stats.chi2.sf(hausman_stat, df)
        return float(hausman_stat), float(p_value)
    except la.LinAlgError:
        return None, None

def evaluate_model(y_true, y_pred):
    return {
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'R2': float(r2_score(y_true, y_pred))
    }

def run_econometric_models(df, output_dir):
    """Run Track A: Econometric Analysis using unscaled data"""
    print("--- Running Track A: Econometric Analysis ---")
    
    panel_data = df.set_index(['Country Code', 'Year'])
    
    independent_vars = [
        'Financial_Development', 'GDP_per_Capita', 'Trade_Openness',
        'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions'
    ]
    dependent_var = 'Renewable_Energy_Adoption'
    
    y = panel_data[dependent_var]
    X = panel_data[independent_vars]
    X = sm.add_constant(X)
    
    results_dict = {}
    
    print("Fitting Pooled OLS...")
    pooled_model = PooledOLS(y, X)
    pooled_res = pooled_model.fit()
    results_dict['Pooled_OLS'] = {
        'params': pooled_res.params.to_dict(),
        'pvalues': pooled_res.pvalues.to_dict(),
        'rsquared': pooled_res.rsquared
    }
    
    print("Fitting Fixed Effects...")
    fe_model = PanelOLS(y, X, entity_effects=True)
    fe_res = fe_model.fit()
    results_dict['Fixed_Effects'] = {
        'params': fe_res.params.to_dict(),
        'pvalues': fe_res.pvalues.to_dict(),
        'rsquared': fe_res.rsquared
    }
    
    print("Fitting Random Effects...")
    re_model = RandomEffects(y, X)
    re_res = re_model.fit()
    results_dict['Random_Effects'] = {
        'params': re_res.params.to_dict(),
        'pvalues': re_res.pvalues.to_dict(),
        'rsquared': re_res.rsquared
    }
    
    print("Running Hausman Test...")
    h_stat, p_val = hausman_test(fe_res, re_res)
    best_model_name = "Fixed_Effects"
    best_res = fe_res
    
    if h_stat is not None:
        best_model_name = "Fixed_Effects" if p_val < 0.05 else "Random_Effects"
        best_res = fe_res if p_val < 0.05 else re_res
        results_dict['Hausman_Test'] = {
            'statistic': h_stat,
            'p_value': p_val,
            'conclusion': f"Reject Null: Use Fixed Effects" if p_val < 0.05 else f"Fail to Reject Null: Use Random Effects"
        }
    else:
        results_dict['Hausman_Test'] = {
            'error': "Matrix inversion failed. Use Fixed Effects conservatively."
        }
        
    # Evaluate best model on test period (2016-2021)
    test_df = df[df['Year'] >= 2016]
    test_multi_index = test_df.set_index(['Country Code', 'Year']).index
    
    # Extract actuals and fitted values
    test_actual = y.loc[test_multi_index]
    test_fitted = best_res.fitted_values.loc[test_multi_index, 'fitted_values']
    
    metrics = evaluate_model(test_actual, test_fitted)
    results_dict['Test_Performance'] = {
        'Model': best_model_name,
        'RMSE': metrics['RMSE'],
        'MAE': metrics['MAE'],
        'R2': metrics['R2']
    }
    results_dict['Test_Predictions'] = test_fitted.tolist()
    
    eco_path = os.path.join(output_dir, 'econometric_results.json')
    with open(eco_path, 'w') as f:
        json.dump(results_dict, f, indent=4)
    print(f"Econometric results saved to {eco_path}")

def run_ml_models(df, output_dir):
    """Run Track B: Machine Learning using scaled data"""
    print("--- Running Track B: Machine Learning ---")
    
    train_df = df[df['Year'] <= 2015].reset_index(drop=True)
    test_df = df[df['Year'] >= 2016].reset_index(drop=True)
    
    independent_vars = [
        'Financial_Development', 'GDP_per_Capita', 'Trade_Openness',
        'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions'
    ]
    dependent_var = 'Renewable_Energy_Adoption'
    
    X_train, y_train = train_df[independent_vars], train_df[dependent_var]
    X_test, y_test = test_df[independent_vars], test_df[dependent_var]
    
    models = {
        'Linear_Regression': LinearRegression(),
        'Ridge_Regression': Ridge(alpha=1.0),
        'Random_Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42)
    }
    
    ml_results = {
        'Test_Index': {
            'Country Code': test_df['Country Code'].tolist(),
            'Year': test_df['Year'].tolist(),
            'Actual': y_test.tolist()
        }
    }
    
    models_dir = os.path.join(output_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        train_preds = model.predict(X_train)
        test_preds = model.predict(X_test)
        
        ml_results[name] = {
            'Train': evaluate_model(y_train, train_preds),
            'Test': evaluate_model(y_test, test_preds),
            'Test_Predictions': test_preds.tolist()
        }
        
        model_path = os.path.join(models_dir, f"{name}.pkl")
        joblib.dump(model, model_path)
    
    metrics_path = os.path.join(output_dir, 'ml_results.json')
    with open(metrics_path, 'w') as f:
        json.dump(ml_results, f, indent=4)
    print(f"ML metrics saved to {metrics_path}")

def main():
    base_dir = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System"
    
    unscaled_path = os.path.join(base_dir, 'master_dataset_unscaled.csv')
    df_unscaled = pd.read_csv(unscaled_path)
    run_econometric_models(df_unscaled, base_dir)
    
    print("\n")
    
    scaled_path = os.path.join(base_dir, 'master_dataset_scaled.csv')
    df_scaled = pd.read_csv(scaled_path)
    run_ml_models(df_scaled, base_dir)

if __name__ == "__main__":
    main()
