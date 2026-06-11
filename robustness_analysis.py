import pandas as pd
import numpy as np
import os
import json
import urllib.request
from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS
import statsmodels.api as sm
import scipy.stats as stats
import numpy.linalg as la
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def hausman_test(fe_res, re_res):
    """
    Perform Hausman test for Fixed Effects vs Random Effects.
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

def get_country_metadata(countries, cache_path='country_metadata.json'):
    """
    Fetch country income level classifications from the World Bank API.
    Cache the results locally to avoid redundant API requests.
    """
    if os.path.exists(cache_path):
        print("Loading country metadata from cache...")
        with open(cache_path, 'r') as f:
            return json.load(f)
            
    print("Fetching country metadata from World Bank API...")
    metadata = {}
    
    for code in countries:
        # Avoid fetching non-country codes if any
        if len(code) != 3:
            continue
        try:
            url = f"http://api.worldbank.org/v2/country/{code}?format=json"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode())
                if len(data) > 1 and data[1] is not None and len(data[1]) > 0:
                    country_info = data[1][0]
                    income_group = country_info.get('incomeLevel', {})
                    metadata[code] = {
                        'name': country_info.get('name', ''),
                        'income_id': income_group.get('id', 'NA'),
                        'income_name': income_group.get('value', 'NA')
                    }
                else:
                    metadata[code] = {'name': code, 'income_id': 'NA', 'income_name': 'NA'}
        except Exception as e:
            print(f"Error fetching metadata for {code}: {e}")
            metadata[code] = {'name': code, 'income_id': 'NA', 'income_name': 'NA'}
            
    with open(cache_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    return metadata

def run_panel_subsample(df, name):
    """
    Runs Pooled OLS, Fixed Effects, and Random Effects on a subset of data.
    """
    if len(df['Country Code'].unique()) < 3:
        return {
            'error': f"Too few countries ({len(df['Country Code'].unique())}) to run panel regression."
        }
        
    panel_data = df.set_index(['Country Code', 'Year'])
    independent_vars = [
        'Financial_Development', 'GDP_per_Capita', 'Trade_Openness',
        'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions'
    ]
    dependent_var = 'Renewable_Energy_Adoption'
    
    y = panel_data[dependent_var]
    X = panel_data[independent_vars]
    X = sm.add_constant(X)
    
    results = {}
    
    # 1. Pooled OLS
    try:
        pooled_model = PooledOLS(y, X)
        pooled_res = pooled_model.fit()
        results['Pooled_OLS'] = {
            'params': pooled_res.params.to_dict(),
            'pvalues': pooled_res.pvalues.to_dict(),
            'rsquared': pooled_res.rsquared
        }
    except Exception as e:
        results['Pooled_OLS'] = {'error': str(e)}
        
    # 2. Fixed Effects
    try:
        fe_model = PanelOLS(y, X, entity_effects=True)
        fe_res = fe_model.fit()
        results['Fixed_Effects'] = {
            'params': fe_res.params.to_dict(),
            'pvalues': fe_res.pvalues.to_dict(),
            'rsquared': fe_res.rsquared
        }
    except Exception as e:
        fe_res = None
        results['Fixed_Effects'] = {'error': str(e)}
        
    # 3. Random Effects
    try:
        re_model = RandomEffects(y, X)
        re_res = re_model.fit()
        results['Random_Effects'] = {
            'params': re_res.params.to_dict(),
            'pvalues': re_res.pvalues.to_dict(),
            'rsquared': re_res.rsquared
        }
    except Exception as e:
        re_res = None
        results['Random_Effects'] = {'error': str(e)}
        
    # 4. Hausman Test
    if fe_res is not None and re_res is not None:
        h_stat, p_val = hausman_test(fe_res, re_res)
        if h_stat is not None:
            conclusion = "Fixed_Effects" if p_val < 0.05 else "Random_Effects"
            results['Hausman_Test'] = {
                'statistic': h_stat,
                'p_value': p_val,
                'preferred_model': conclusion
            }
        else:
            results['Hausman_Test'] = {'error': "Matrix inversion failed."}
            
    return results

def main():
    base_dir = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System"
    unscaled_path = os.path.join(base_dir, 'master_dataset_unscaled.csv')
    df = pd.read_csv(unscaled_path)
    
    unique_countries = df['Country Code'].unique().tolist()
    metadata = get_country_metadata(unique_countries)
    
    # IMF Advanced Economies list (ISO3)
    advanced_countries = {
        'USA', 'CAN', 'GBR', 'DEU', 'FRA', 'ITA', 'JPN', 'AUS', 'NZL',
        'AUT', 'BEL', 'CYP', 'EST', 'FIN', 'GRC', 'IRL', 'LTU', 'LUX',
        'LVA', 'MLT', 'NLD', 'PRT', 'SVK', 'SVN', 'ESP', 'CHE', 'DNK',
        'ISL', 'NOR', 'SWE', 'HKG', 'KOR', 'SGP', 'MAC', 'ISR'
    }
    
    # Map country codes to classifications
    df['Income_Group'] = df['Country Code'].map(lambda c: metadata.get(c, {}).get('income_id', 'NA'))
    df['Development_Group'] = df['Country Code'].map(lambda c: 'Advanced' if c in advanced_countries else 'Developing')
    
    # Show value counts of classifications
    country_groups = df.drop_duplicates(subset=['Country Code'])
    print("\n--- Sample Sizes by Group ---")
    print(country_groups['Income_Group'].value_counts())
    print(country_groups['Development_Group'].value_counts())
    
    # Define sub-samples
    subsamples = {
        'Global': df,
        'High_Income': df[df['Income_Group'] == 'HIC'],
        'Upper_Middle_Income': df[df['Income_Group'] == 'UMC'],
        'Lower_Middle_Income': df[df['Income_Group'] == 'LMC'],
        'Low_Income': df[df['Income_Group'] == 'LIC'],
        'Advanced_Economies': df[df['Development_Group'] == 'Advanced'],
        'Developing_Economies': df[df['Development_Group'] == 'Developing']
    }
    
    robustness_results = {}
    
    for name, sub_df in subsamples.items():
        print(f"\nRunning panel regression for sub-sample: {name} ({len(sub_df['Country Code'].unique())} countries, {len(sub_df)} obs)...")
        robustness_results[name] = run_panel_subsample(sub_df, name)
        
    # Export results to JSON
    robust_path = os.path.join(base_dir, 'robustness_results.json')
    with open(robust_path, 'w') as f:
        json.dump(robustness_results, f, indent=4)
        
    print(f"\nRobustness results successfully written to {robust_path}")
    
    # Generate Markdown Summary Tables for coefficients of interest
    variables_of_interest = [
        'GDP_per_Capita', 'Financial_Development', 'Trade_Openness',
        'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions'
    ]
    
    print("\n\n=== ROBUSTNESS SUMMARY (RANDOM EFFECTS COEFFICIENTS) ===")
    print("Format: Coefficient (p-value). Asterisks denote significance: *p<0.1, **p<0.05, ***p<0.01\n")
    
    header = f"| Variable | " + " | ".join(subsamples.keys()) + " |"
    divider = "| :--- | " + " | ".join([":---:" for _ in subsamples.keys()]) + " |"
    print(header)
    print(divider)
    
    for var in variables_of_interest:
        row = f"| **{var}** | "
        cols = []
        for name in subsamples.keys():
            model_res = robustness_results[name].get('Random_Effects', {})
            if 'error' in model_res or not model_res:
                cols.append("N/A")
                continue
            coef = model_res['params'].get(var, None)
            pval = model_res['pvalues'].get(var, None)
            
            if coef is None or pval is None:
                cols.append("N/A")
                continue
                
            stars = ""
            if pval < 0.01:
                stars = "***"
            elif pval < 0.05:
                stars = "**"
            elif pval < 0.1:
                stars = "*"
                
            cols.append(f"{coef:.5f}{stars} ({pval:.3f})")
        row += " | ".join(cols) + " |"
        print(row)
        
    print("\n=== ROBUSTNESS SUMMARY (FIXED EFFECTS COEFFICIENTS) ===")
    print(header)
    print(divider)
    for var in variables_of_interest:
        row = f"| **{var}** | "
        cols = []
        for name in subsamples.keys():
            model_res = robustness_results[name].get('Fixed_Effects', {})
            if 'error' in model_res or not model_res:
                cols.append("N/A")
                continue
            coef = model_res['params'].get(var, None)
            pval = model_res['pvalues'].get(var, None)
            
            if coef is None or pval is None:
                cols.append("N/A")
                continue
                
            stars = ""
            if pval < 0.01:
                stars = "***"
            elif pval < 0.05:
                stars = "**"
            elif pval < 0.1:
                stars = "*"
                
            cols.append(f"{coef:.5f}{stars} ({pval:.3f})")
        row += " | ".join(cols) + " |"
        print(row)

if __name__ == "__main__":
    main()
