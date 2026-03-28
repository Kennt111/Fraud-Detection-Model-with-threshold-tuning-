
# Credit Card Fraud Detection with Threshold Optimization

This project builds a machine learning model to detect fraudulent credit card transactions.  
Instead of relying on the default prediction threshold (0.5), I adjust it to improve fraud detection performance.

## What I did

- Cleaned the dataset and removed unnecessary columns
- Created some simple features:
  - hour and day from transaction time
  - age from date of birth
  - distance between customer and merchant
  - customer spending behavior (average amount and ratio)
- Built a pipeline using:
  - OneHotEncoding for categorical variables
  - Random Forest classifier
- Handled class imbalance using `class_weight="balanced"`
- Tuned the prediction threshold to improve recall

## Why threshold tuning?

By default, models classify fraud when probability > 0.5.  
In fraud detection, this is not ideal because missing fraud is usually worse than having false alarms.

So instead, I tested multiple thresholds and selected one that:
- keeps recall above 80%
- maximizes F1 score

## Results

After tuning the threshold, the best value found was:

**Threshold: 0.24**

This makes the model more sensitive to fraud.

### Performance

Confusion Matrix:
[[110667 48]
[ 83 346]]


Classification Report:

- Fraud (1):
  - Precision: 0.88
  - Recall: 0.81
  - F1-score: 0.84

### Interpretation

- The model detects around **81% of fraudulent transactions**
- Precision is also strong (88%), meaning most flagged transactions are actually fraud
- Some false positives exist, but this is expected when prioritizing recall

Overall, the model achieves a good balance between detecting fraud and avoiding too many false alarms.


The project includes a few simple plots to better understand model behavior:

- Precision vs Recall vs Threshold → helps choose the best threshold  
- Confusion Matrix → shows prediction performance  


## Visualizations
<img width="640" height="480" alt="Precision vs Recall" src="https://github.com/user-attachments/assets/747194a2-e3b4-4de9-8ea2-9e49e46a2ecc" />
<img width="640" height="480" alt="Confusion Matrix" src="https://github.com/user-attachments/assets/6c6b87ef-7f20-4930-b8ba-d33d7c5586b2" />

## Tech stack

- Python
- pandas / numpy
- scikit-learn
- matplotlib
