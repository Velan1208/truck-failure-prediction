# Predicting Truck Component Failure

**Live dashboard:** https://truck-failure-prediction-jg3vrr7uadzcc38eiwb5kf.streamlit.app/

## Problem
Sudden part failures stop trucks. Replacing parts too early wastes money.
This project predicts which trucks are close to a failure.

## Data
SCANIA Component X, real anonymised truck data:
https://researchdata.se/en/catalogue/dataset/2024-34

## Method
1. Made labels (0 to 4) from repair records.
2. Made features from how readings change and how usage is spread.
3. Trained 3 LightGBM models and averaged them.
4. Lowered the at-risk probabilities (scale 0.251, chosen on validation).
5. Chose the class with the lowest expected cost.

## Test results (5,045 trucks)
| Measure | Result |
|---|---|
| Model cost | 34,834 |
| Best simple rule | 49,671 |
| Cost saving | 30% |
| At-risk trucks caught | 87 of 142 |
| Healthy trucks warned | 1,350 of 4,903 |

## Limits
It misses some failures and gives many false warnings.
It is a screening tool, not a final decision.
The dashboard shows validation trucks, not test trucks.
