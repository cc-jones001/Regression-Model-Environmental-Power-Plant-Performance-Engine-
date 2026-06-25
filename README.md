# Environmental Power Plant Performance Engine

### Overview
This project builds a complete, end-to-end machine learning regression pipeline to predict the net hourly electrical energy output (PE) of a Combined Cycle Power Plant (CCPP). Using real-world sensor data from the UCI Machine Learning Repository, the model helps understand how ambient conditions affect power generation efficiency.

Combined Cycle Power Plants generate electricity by combining gas and steam turbines. Their output depends heavily on environmental factors like temperature, pressure, and humidity. This project answers: “Can we predict power output accurately from sensor readings alone?”

### Dataset
**Source**: UCI Combined Cycle Power Plant Dataset  
**Size**: 9,568 data points collected over 6 years  
**Features**: 
1. AT - Ambient Temperature (°C)
2. V - Exhaust Vacuum (cm Hg) 
3. AP - Ambient Pressure (millibar)
4. RH - Relative Humidity (%)
5. PE - Net Hourly Electrical Energy Output (MW) ← target variable

### Workflow & Methodology
1. **Data Cleaning & EDA**  
   - Checked for missing values, outliers, and data distribution
   - Correlation analysis between features and PE
   - Visualized relationships with scatter plots and heatmaps

2. **Feature Engineering**  
   - No feature transformation needed; data was already normalized
   - Train/test split: 80/20

3. **Modeling**  
   - **Linear Regression**: Baseline model from scratch using normal equation
   - **Ridge Regression**: L2 regularization to reduce overfitting 
   - **Gradient Descent from Scratch**: Implemented custom optimizer to understand backpropagation
   - Hyperparameter tuning for alpha in Ridge Regression

4. **Evaluation**  
   - Metrics: Mean Squared Error (MSE), R² Score, MAE
   - Learning curves to check bias vs variance
   - Residual plots to validate model assumptions

### Results
| Model | MSE | R² Score |
| --- | --- | --- |
| Linear Regression | 0.0112 | 0.93 |
| Ridge Regression α=0.1 | 0.0110 | 0.93 |
| Custom Gradient Descent | 0.0115 | 0.92 |

**Key Insight**: Ambient Temperature and Exhaust Vacuum have the strongest negative correlation with power output. As temperature rises, power output drops significantly due to lower air density.

### How to Run
```bash
# 1. Clone repo
git clone https://github.com/cc-jones001/Regression-Model-Environmental-Power-Plant-Performance-Engine-.git

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open notebook
jupyter notebook _Environmental Power Plant Performance Engine project.ipynb
