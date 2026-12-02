# Environmental Power Plant Performance Engine

An end-to-end machine learning regression pipeline that predicts the **net hourly electrical energy output (PE)**
of a combined-cycle power plant from four ambient sensor readings, and explains how environmental conditions
drive output.

Combined-cycle plants generate electricity with a gas turbine and a steam turbine together. Their output depends
heavily on the weather: hot, thin air means less air mass through the gas turbine and less power. This project
asks: *how accurately can power output be predicted from ambient sensor readings alone?*

**Result:** a gradient-boosting model predicts hourly output with **R² 0.963** and a mean absolute error of
**2.3 MW** (about 0.5% of typical output) on held-out data. A plain linear regression, implemented from scratch,
reaches R² 0.928.

## Dataset

**Source:** [UCI Combined Cycle Power Plant dataset](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)
(Tüfekci, 2014): 9,568 hourly averages collected from 2006 to 2011 with the plant at full load.

| Column | Meaning | Unit | Correlation with PE |
|---|---|---|---|
| AT | Ambient temperature | °C | −0.95 |
| V | Exhaust vacuum | cm Hg | −0.87 |
| AP | Ambient pressure | mbar | +0.52 |
| RH | Relative humidity | % | +0.39 |
| **PE** | **Net hourly electrical output (target)** | **MW** | |

`Powerplants.ods` holds the data. Its five sheets contain the same rows in five different shuffles (UCI supplies
them for 5×2 cross-validation), so the notebook uses one sheet and checks that the others are identical.
`combined+cycle+power+plant.zip` is the original UCI download.

## Method

1. **Data quality:** no missing values. **41 exact duplicate rows were removed** before splitting so the same
   reading can't appear in both training and test data (9,527 rows remain).
2. **Exploratory analysis:** distributions, scatter plots against PE, and a correlation heatmap. AT and V are
   strongly correlated with each other (r ≈ 0.84).
3. **Split:** features (AT, V, AP, RH) and target (PE) are separated first. 80% training (7,621 rows), 20% test
   (1,906 rows). The test set is used **once**, for the final evaluation.
4. **Scaling:** features are standardised using **training-set statistics only**, then the same transform is
   applied to the test set. All cross-validation runs scaling inside a pipeline, so no fold sees statistics
   from data it is evaluated on.
5. **Linear regression from scratch:**
   - **Normal equation**, solved with `np.linalg.solve`. It matches scikit-learn's `LinearRegression` to 1e-12.
   - **Batch gradient descent**, with an optional L2 penalty, training/validation loss tracking and a
     learning-rate comparison. It converges to the same coefficients as the normal equation.
6. **Ridge regression:** α tuned over 10⁻³–10³ with 5-fold cross-validation.
7. **Non-linear models:** degree-3 polynomial ridge, random forest and histogram gradient boosting, all
   compared with 5-fold cross-validation on the training set.
8. **Evaluation:** R², RMSE and MAE in MW on the held-out test set, residual plots and learning curves.
9. **Interpretation:** coefficients in MW per unit, and permutation importance.

## Results (held-out test set, 1,906 hours)

| Model | R² | RMSE (MW) | MAE (MW) |
|---|---|---|---|
| **Gradient boosting** | **0.963** | **3.29** | **2.31** |
| Random forest | 0.960 | 3.45 | 2.43 |
| Polynomial (degree 3) + ridge | 0.939 | 4.23 | 3.27 |
| Linear regression: normal equation (from scratch) | 0.928 | 4.59 | 3.62 |
| Linear regression: gradient descent (from scratch) | 0.928 | 4.59 | 3.62 |
| Linear regression (scikit-learn) | 0.928 | 4.59 | 3.62 |
| Ridge (cross-validated α) | 0.928 | 4.59 | 3.62 |
| Baseline: always predict the training mean | 0.000 | 17.14 | 14.97 |

Cross-validated scores on the training set agree with the test results: gradient boosting 3.21 ± 0.12 MW RMSE,
linear regression 4.55 ± 0.12 MW.

## Key findings

- **Ambient temperature dominates.** Holding the other readings fixed, each extra 1 °C costs about **2 MW**.
  Across the observed 2–37 °C range that is a swing of roughly 70 MW, about 15% of output. Hotter air is less
  dense, so the gas turbine takes in less air mass.
- **Exhaust vacuum** is the second most important factor. Humidity and pressure have small effects.
- **Regularisation doesn't help here.** Ridge's best α is the smallest one tried: with ~7,600 rows and 4
  features, the linear model doesn't overfit.
- **The linear model is limited by bias, not variance.** Its training and validation errors converge to the same
  ~4.5 MW (learning curve), and its residuals show a U-shaped pattern. Tree ensembles capture the curvature and
  feature interactions and cut the error by about 28%.

## Limitations

- The data covers full-load operation only, so it doesn't represent part-load or start-up conditions.
- There are no timestamps, so the split is random rather than chronological. A production model should be
  validated on a later time period to detect drift, such as equipment ageing.

## How to run

```bash
git clone https://github.com/cc-jones001/Regression-Model-Environmental-Power-Plant-Performance-Engine-.git
cd Regression-Model-Environmental-Power-Plant-Performance-Engine-
pip install -r requirements.txt
jupyter notebook power_plant_regression.ipynb
```

The notebook runs top to bottom in a few minutes on a laptop. All randomness is seeded (`SEED = 42`), so results are reproducible.

## Project structure

```
├── power_plant_regression.ipynb     full analysis (with outputs)
├── Powerplants.ods                  dataset (UCI CCPP)
├── combined+cycle+power+plant.zip   original UCI download
├── requirements.txt
└── LICENSE
```
