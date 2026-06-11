import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import joblib
import os
import subprocess

st.set_page_config(page_title="Renewable Energy Adoption Dashboard", page_icon="🌍", layout="wide")

BASE_DIR = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System"
DATA_UNSCALED_PATH = os.path.join(BASE_DIR, "master_dataset_unscaled.csv")
DATA_SCALED_PATH = os.path.join(BASE_DIR, "master_dataset_scaled.csv")
ECO_RESULTS_PATH = os.path.join(BASE_DIR, "econometric_results.json")
ML_RESULTS_PATH = os.path.join(BASE_DIR, "ml_results.json")
ROBUST_RESULTS_PATH = os.path.join(BASE_DIR, "robustness_results.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

@st.cache_data
def load_data(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_resource
def load_model(model_name):
    path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None

def run_script(script_name):
    script_path = os.path.join(BASE_DIR, script_name)
    try:
        result = subprocess.run(["python", script_path], capture_output=True, text=True, cwd=BASE_DIR)
        if result.returncode == 0:
            st.success(f"Successfully ran {script_name}!")
        else:
            st.error(f"Error running {script_name}:\n{result.stderr}")
    except Exception as e:
        st.error(f"Exception: {e}")

df_unscaled = load_data(DATA_UNSCALED_PATH)
df_scaled = load_data(DATA_SCALED_PATH)
eco_results = load_json(ECO_RESULTS_PATH)
ml_results = load_json(ML_RESULTS_PATH)
robust_results = load_json(ROBUST_RESULTS_PATH)

st.sidebar.title("⚙️ Control Panel")
st.sidebar.subheader("Data Management")
uploaded_file = st.sidebar.file_uploader("Upload New Dataset (Zip/Excel)", type=['xlsx', 'zip', 'csv'])
if uploaded_file is not None:
    st.sidebar.success("File uploaded successfully. (Placeholder for extraction logic)")

st.sidebar.subheader("Pipeline Triggers")
if st.sidebar.button("Run Data Preprocessing"):
    with st.spinner("Running preprocessing.py..."):
        run_script("preprocessing.py")
        st.cache_data.clear()
        st.rerun()

if st.sidebar.button("Retrain Models"):
    with st.spinner("Running modeling.py..."):
        run_script("modeling.py")
        st.cache_data.clear()
        st.rerun()

if st.sidebar.button("Run Robustness Analysis"):
    with st.spinner("Running robustness_analysis.py..."):
        run_script("robustness_analysis.py")
        st.cache_data.clear()
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("Developed for K134 - Predict Renewable Energy Adoption System")

st.title("🌍 Renewable Energy Adoption Dashboard")
st.markdown("Analyze historical trends, compare econometric and machine learning models, and forecast renewable energy adoption based on macroeconomic indicators.")

tab1, tab2, tab3, tab4 = st.tabs([
    "🌎 Global Insights", 
    "📍 Country-Specific Analysis", 
    "📊 Model Performance", 
    "🔍 Robustness & Sub-Samples"
])

# ----------------------------------
# TAB 1: GLOBAL INSIGHTS
# ----------------------------------
with tab1:
    if df_unscaled is not None:
        # KPI Metrics for latest year
        latest_year = int(df_unscaled['Year'].max())
        df_latest = df_unscaled[df_unscaled['Year'] == latest_year]
        
        global_avg = df_latest['Renewable_Energy_Adoption'].mean()
        top_country = df_latest.loc[df_latest['Renewable_Energy_Adoption'].idxmax()]
        lowest_country = df_latest.loc[df_latest['Renewable_Energy_Adoption'].idxmin()]
        
        st.subheader(f"Global Overview ({latest_year})")
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Global Average Adoption", f"{global_avg:.2f}%")
        kpi2.metric("Top Performing Country", top_country['Country Code'], f"{top_country['Renewable_Energy_Adoption']:.2f}%")
        kpi3.metric("Lowest Performing Country", lowest_country['Country Code'], f"{lowest_country['Renewable_Energy_Adoption']:.2f}%")
        
        st.markdown("---")
        
        # Line Chart & Map
        col1, col2 = st.columns([1, 1])
        with col1:
            global_trend = df_unscaled.groupby('Year')['Renewable_Energy_Adoption'].mean().reset_index()
            fig_trend = px.line(global_trend, x='Year', y='Renewable_Energy_Adoption', 
                                title='Average Global Renewable Energy Adoption (2000-2021)',
                                markers=True, line_shape='spline')
            fig_trend.update_layout(xaxis_title='Year', yaxis_title='Adoption %')
            st.plotly_chart(fig_trend, use_container_width=True)
            
        with col2:
            fig_map = px.choropleth(df_latest, locations="Country Code",
                                    color="Renewable_Energy_Adoption", 
                                    hover_name="Country Code",
                                    color_continuous_scale=px.colors.sequential.Greens,
                                    title=f"Renewable Energy Adoption by Country ({latest_year})")
            fig_map.update_layout(geo=dict(showframe=False, showcoastlines=True, projection_type='equirectangular'), margin={"r":0,"t":40,"l":0,"b":0})
            st.plotly_chart(fig_map, use_container_width=True)
        
        st.markdown("---")
        
        # Top 10 / Bottom 10
        st.subheader(f"Top and Bottom Performers ({latest_year})")
        col_bar1, col_bar2 = st.columns(2)
        
        df_sorted = df_latest.sort_values(by='Renewable_Energy_Adoption', ascending=False)
        top_10 = df_sorted.head(10)
        bottom_10 = df_sorted.tail(10).sort_values(by='Renewable_Energy_Adoption', ascending=True)
        
        with col_bar1:
            fig_top = px.bar(top_10, x='Renewable_Energy_Adoption', y='Country Code', orientation='h',
                             title='Top 10 Countries by Adoption', color='Renewable_Energy_Adoption', color_continuous_scale='Greens')
            fig_top.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_top, use_container_width=True)
            
        with col_bar2:
            fig_bot = px.bar(bottom_10, x='Renewable_Energy_Adoption', y='Country Code', orientation='h',
                             title='Bottom 10 Countries by Adoption', color='Renewable_Energy_Adoption', color_continuous_scale='Reds')
            fig_bot.update_layout(yaxis={'categoryorder':'total descending'})
            st.plotly_chart(fig_bot, use_container_width=True)
            
        # Correlation Heatmap
        st.markdown("---")
        st.subheader("Global Correlation Matrix")
        corr_cols = [
            'Renewable_Energy_Adoption', 'Financial_Development', 'GDP_per_Capita', 
            'Trade_Openness', 'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions'
        ]
        corr_matrix = df_unscaled[corr_cols].corr()
        fig_corr = px.imshow(corr_matrix, text_auto=".2f", aspect="auto", color_continuous_scale='RdBu_r')
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.warning("Data not found. Please run preprocessing from the sidebar.")

# ----------------------------------
# TAB 2: COUNTRY-SPECIFIC ANALYSIS
# ----------------------------------
with tab2:
    if df_unscaled is not None and ml_results is not None:
        st.header("Country-Specific Historical Data & Predictions")
        
        countries = ['World'] + list(df_unscaled['Country Code'].unique())
        selected_country = st.selectbox("Select a Region", countries)
        
        if selected_country == 'World':
            country_data = df_unscaled.groupby('Year').mean(numeric_only=True).reset_index()
            country_data['Country Code'] = 'World'
            st.info("Displaying global average values across all features.")
        else:
            country_data = df_unscaled[df_unscaled['Country Code'] == selected_country]
            
        st.subheader(f"Historical Features for {selected_country}")
        st.dataframe(country_data.style.format(precision=2))
        
        # Plotting predictions vs actuals
        st.subheader("Predictive Models vs Actual Data (Test Period: 2016-2021)")
        
        fig_pred = go.Figure()
        
        # Plot Actuals (Full Timeline)
        fig_pred.add_trace(go.Scatter(x=country_data['Year'], y=country_data['Renewable_Energy_Adoption'], 
                                      mode='lines+markers', name='Actual Adoption', line=dict(color='black', width=3)))
        
        # Load test index
        test_index = ml_results.get('Test_Index', {})
        if test_index:
            t_countries = np.array(test_index['Country Code'])
            t_years = np.array(test_index['Year'])
            
            if selected_country == 'World':
                # For world, we average predictions by year
                test_years_unique = np.unique(t_years)
                model_names = [m for m in ml_results.keys() if m != 'Test_Index']
                colors = ['red', 'blue', 'green', 'orange']
                
                for idx, model_name in enumerate(model_names):
                    preds = np.array(ml_results[model_name]['Test_Predictions'])
                    # Group predictions by year and average
                    avg_preds = []
                    for y_yr in test_years_unique:
                        mask = t_years == y_yr
                        avg_preds.append(np.mean(preds[mask]))
                        
                    fig_pred.add_trace(go.Scatter(x=test_years_unique, y=avg_preds, 
                                                  mode='lines+markers', name=f'{model_name} (Pred)', 
                                                  line=dict(color=colors[idx%len(colors)], dash='dash')))
            else:
                mask = t_countries == selected_country
                if np.any(mask):
                    test_years_specific = t_years[mask]
                    
                    model_names = [m for m in ml_results.keys() if m != 'Test_Index']
                    colors = ['red', 'blue', 'green', 'orange']
                    
                    for idx, model_name in enumerate(model_names):
                        preds = np.array(ml_results[model_name]['Test_Predictions'])[mask]
                        
                        fig_pred.add_trace(go.Scatter(x=test_years_specific, y=preds, 
                                                      mode='lines+markers', name=f'{model_name} (Pred)', 
                                                      line=dict(color=colors[idx%len(colors)], dash='dash')))
        
        fig_pred.add_vline(x=2015.5, line_width=2, line_dash="dash", line_color="gray")
        fig_pred.add_annotation(x=2014, y=country_data['Renewable_Energy_Adoption'].max(), text="Training Phase", showarrow=False)
        fig_pred.add_annotation(x=2017, y=country_data['Renewable_Energy_Adoption'].max(), text="Testing Phase", showarrow=False)
        
        fig_pred.update_layout(title=f"Actual vs Predicted Renewable Energy Adoption - {selected_country}",
                               xaxis_title="Year", yaxis_title="Adoption %")
        st.plotly_chart(fig_pred, use_container_width=True)

# ----------------------------------
# TAB 3: MODEL PERFORMANCE
# ----------------------------------
with tab3:
    st.header("Comprehensive Modeling Benchmarks (Test Set: 2016-2021)")
    
    if eco_results and ml_results:
        # Build comparative dataframe
        comparison_data = []
        
        # Track A
        eco_perf = eco_results.get("Test_Performance", {})
        if eco_perf:
            comparison_data.append({
                "Track": "Track A (Econometric)",
                "Model": eco_perf.get("Model", "Econometric Model").replace("_", " "),
                "RMSE": eco_perf.get("RMSE", 0),
                "MAE": eco_perf.get("MAE", 0),
                "R²": eco_perf.get("R2", 0)
            })
            
        # Track B
        for model_name, metrics in ml_results.items():
            if model_name == 'Test_Index': continue
            comparison_data.append({
                "Track": "Track B (Machine Learning)",
                "Model": model_name.replace("_", " "),
                "RMSE": metrics["Test"]["RMSE"],
                "MAE": metrics["Test"]["MAE"],
                "R²": metrics["Test"]["R2"]
            })
            
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df.style.format(precision=4).highlight_max(subset=['R²'], color='lightgreen')
                     .highlight_min(subset=['RMSE', 'MAE'], color='lightgreen'))
        
        # Error/Residuals Plot
        st.subheader("Residuals Distribution (Actual - Predicted)")
        
        test_index = ml_results.get('Test_Index', {})
        if test_index:
            actuals = np.array(test_index['Actual'])
            
            residual_records = []
            
            # Track A Residuals
            if "Test_Predictions" in eco_results:
                eco_preds = np.array(eco_results["Test_Predictions"])
                resids = actuals - eco_preds
                for r in resids:
                    residual_records.append({'Model': eco_perf.get("Model", "Econometric").replace("_", " "), 'Residual': r})
            
            # Track B Residuals
            for model_name, metrics in ml_results.items():
                if model_name == 'Test_Index': continue
                preds = np.array(metrics['Test_Predictions'])
                resids = actuals - preds
                for r in resids:
                    residual_records.append({'Model': model_name.replace("_", " "), 'Residual': r})
                    
            df_resid = pd.DataFrame(residual_records)
            fig_resid = px.box(df_resid, x='Model', y='Residual', color='Model', 
                               title='Test Set Residuals Box Plot (Zero line indicates perfect prediction)')
            fig_resid.add_hline(y=0, line_dash="dash", line_color="black")
            st.plotly_chart(fig_resid, use_container_width=True)
            
    else:
        st.warning("Model results not found. Please run the modeling pipeline.")

# ----------------------------------
# TAB 4: ROBUSTNESS & SUB-SAMPLES
# ----------------------------------
with tab4:
    st.header("🔍 Robustness Checks & Sub-Sample Panel Regressions")
    st.markdown("""
    This analysis segments the 165-country dataset into various sub-samples based on **World Bank Income Level** and 
    **IMF Development Stage** to evaluate the stability of regression coefficients. 
    It reveals how macroeconomic drivers change in direction and significance depending on a country's economic structure.
    """)
    
    if robust_results:
        subsamples = ['Global', 'High_Income', 'Upper_Middle_Income', 'Lower_Middle_Income', 'Low_Income', 'Advanced_Economies', 'Developing_Economies']
        variables = ['GDP_per_Capita', 'Financial_Development', 'Trade_Openness', 'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions']
        
        # Select regression model
        model_type = st.selectbox("Select Panel Model Type", ["Random_Effects", "Fixed_Effects", "Pooled_OLS"], key="robust_model_select")
        
        # Build comparative dataframe table
        table_data = []
        for var in variables:
            row_dict = {"Independent Variable": var.replace("_", " ")}
            for grp in subsamples:
                grp_res = robust_results.get(grp, {}).get(model_type, {})
                if grp_res and 'params' in grp_res and var in grp_res['params']:
                    coef = grp_res['params'][var]
                    pval = grp_res['pvalues'][var]
                    stars = ""
                    if pval < 0.01: stars = "***"
                    elif pval < 0.05: stars = "**"
                    elif pval < 0.1: stars = "*"
                    row_dict[grp.replace("_", " ")] = f"{coef:.5f}{stars} ({pval:.3f})"
                else:
                    row_dict[grp.replace("_", " ")] = "N/A"
            table_data.append(row_dict)
            
        df_table = pd.DataFrame(table_data)
        
        st.subheader(f"Sub-Sample Coefficients Table ({model_type.replace('_', ' ')})")
        st.dataframe(df_table, use_container_width=True)
        st.markdown("*Note: Asterisks denote statistical significance: \*p<0.1, \*\*p<0.05, \*\*\*p<0.01. Parentheses contain p-values.*")
        
        st.markdown("---")
        
        # Visualizer Chart
        st.subheader("📊 Visual Coefficient comparison across Groups")
        selected_var = st.selectbox("Select Macroeconomic Variable to Compare", variables, format_func=lambda x: x.replace("_", " "))
        
        bar_data = []
        for grp in subsamples:
            grp_res = robust_results.get(grp, {}).get(model_type, {})
            if grp_res and 'params' in grp_res and selected_var in grp_res['params']:
                coef = grp_res['params'][selected_var]
                pval = grp_res['pvalues'][selected_var]
                significant = pval < 0.05
                bar_data.append({
                    "Sub-Sample Group": grp.replace("_", " "),
                    "Coefficient": coef,
                    "p-value": pval,
                    "Significance": "Significant (p < 0.05)" if significant else "Insignificant (p >= 0.05)",
                    "Sign": "Positive" if coef > 0 else "Negative"
                })
        
        df_bar = pd.DataFrame(bar_data)
        if not df_bar.empty:
            # Color map and transparency representing significance
            opacities = df_bar["p-value"].apply(lambda p: 1.0 if p < 0.05 else 0.35).tolist()
            
            fig_bar = px.bar(
                df_bar,
                x="Sub-Sample Group",
                y="Coefficient",
                color="Sign",
                color_discrete_map={"Positive": "#2ca02c", "Negative": "#d62728"},
                hover_data=["p-value", "Significance"],
                title=f"Coefficients of '{selected_var.replace('_', ' ')}' across Country Segments"
            )
            fig_bar.add_hline(y=0, line_dash="dash", line_color="black")
            
            # Update trace opacities manually since Plotly doesn't easily map alpha to a column in px.bar
            for idx, trace in enumerate(fig_bar.data):
                # Match rows belonging to this color category
                sign_val = trace.name
                subset_indices = df_bar[df_bar["Sign"] == sign_val].index
                # Generate matching opacity list for the subset
                trace.marker.opacity = [df_bar.loc[i, "p-value"].apply(lambda p: 1.0 if p < 0.05 else 0.35) if hasattr(df_bar.loc[i, "p-value"], "apply") else (1.0 if df_bar.loc[i, "p-value"] < 0.05 else 0.35) for i in subset_indices]
            
            fig_bar.update_layout(xaxis_title="Country Group", yaxis_title="Estimated Coefficient Value")
            st.plotly_chart(fig_bar, use_container_width=True)
            st.info("💡 **Visual Tip**: Faded/transparent bars represent coefficients that are **not** statistically significant ($p \ge 0.05$). Solid green bars show statistically significant positive relationships; solid red bars show statistically significant negative relationships.")
            
            # Add short text analysis based on selections
            st.subheader("Key Findings & Economics Interpretation")
            if selected_var == 'GDP_per_Capita':
                st.markdown("""
                * **GDP per Capita** shows a major **sign reversal**:
                  * It is **positive and significant** in High-Income and Advanced Economies, indicating that wealthier nations have the capital capacity to transition to renewables.
                  * It is **negative and significant** in Middle-Income and Low-Income Groups. As developing countries grow, their overall energy consumption rises rapidly. Because they scale up fossil-based grids (coal, gas, oil) faster than renewables to meet baseline electricity needs, the *percentage share* of renewables actually declines.
                """)
            elif selected_var == 'Financial_Development':
                st.markdown("""
                * **Financial Development** (domestic credit to private sector):
                  * It is **statistically insignificant** in High-Income and Advanced Economies.
                  * It is **strongly negative and highly significant** in developing groups (especially Low-Income, with a coefficient of $-0.29$). This indicates that financial markets in developing countries predominantly channel private credit to traditional carbon-heavy industries, mining, and fossil fuel power plants, rather than green energy.
                """)
            elif selected_var == 'Urbanization':
                st.markdown("""
                * **Urbanization** displays a stark **sign reversal**:
                  * It is **positive and significant** in Advanced and High-Income countries, where urban centers act as hubs for green policy, service economies, and smart grids.
                  * It is **strongly negative and highly significant** in developing and Low-Income countries. This is because rural populations in developing nations rely heavily on traditional biomass (wood/waste, which count as renewable energy), but when they migrate to cities, they transition to grid electricity (heavily fossil-fuel based) and fossil fuels for transportation and cooking, driving down the renewable share.
                """)
            elif selected_var == 'FDI':
                st.markdown("""
                * **FDI Inflows**:
                  * It has a **negative** relationship in advanced and high-income countries.
                  * It has a **strongly positive and significant** effect ($+0.42$) in Low-Income countries. This suggests that FDI is a major driver of green technology transfer to the poorest nations (e.g., through multilateral climate finance, development assistance, and foreign-backed wind/solar projects).
                """)
            elif selected_var == 'Trade_Openness':
                st.markdown("""
                * **Trade Openness**:
                  * It is **positive and significant** in advanced economies (importing clean technologies) and low-income countries (opening access to clean equipment).
                  * It is **negative and significant** in upper-middle and developing economies, which often engage in export-oriented manufacturing that relies heavily on cheap, fossil-based energy.
                """)
            else:
                st.markdown("Select other variables to see their interpretations and how they compare across groups.")
    else:
        st.warning("Robustness results not found. Please click 'Run Robustness Analysis' in the sidebar to generate the sub-sample results.")
