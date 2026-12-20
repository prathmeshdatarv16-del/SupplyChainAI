# SupplyChainAI — Late Delivery Risk Prediction

I started this project to put the machine learning concepts I had learned into practice on a real supply chain dataset. The idea was simple: can we predict whether an order is likely to be delivered late, using information available when the order is placed?

I did not want to just train one classifier and report its accuracy. I wanted to understand the data first, compare different models, and figure out why the results were not improving.

## Dataset

I used the DataCo Supply Chain dataset, which contains 180,519 records and 53 original columns. The target is `Late_delivery_risk` (1 = late delivery risk, 0 = no late delivery risk according to the dataset).

The original CSV is not included in this repository. It contains customer information and is not needed to view the notebook or its recorded results.

## What I worked on

- **EDA and preprocessing:** checked missing values, duplicate rows, correlations, categorical trends and outliers. I kept unusual values when they appeared reasonable rather than dropping them blindly.
- **Feature selection:** removed identifiers, redundant columns, personal customer information and fields that would reveal the delivery outcome, including actual shipping days and delivery status.
- **Feature engineering:** extracted the year, month, day of the week and hour from the order date. The final model input contains 18 features.
- **Model training:** used preprocessing pipelines, randomized hyperparameter search and time-based cross-validation. The final split is chronological: 70% training, 15% validation and 15% testing.
- **Experiments:** compared classical ML models, PCA, CatBoost and an artificial neural network with dropout and early stopping.
- **Model persistence:** cached fitted search objects and pipelines in Google Drive to avoid repeatedly training the classical models after Colab disconnects.

## Results

These are the validation accuracies saved in the final notebook, not test-set results.

| Model / approach | Validation accuracy |
| --- | ---: |
| XGBoost | 71.17% |
| Rule-based baseline | 71.17% |
| Random forest | 71.14% |
| PCA + XGBoost | 71.07% |
| ANN | 70.89% |
| CatBoost | 70.87% |
| Linear SVM | 68.93% |
| Shipping-mode baseline | 68.88% |
| KNN | 68.60% |

### What I found

The most interesting part of the project was that moving to more complex models did not necessarily improve the results. Permutation importance and further analysis pointed to shipping mode, scheduled shipment days and the order hour.

A simple rule based on shipping mode and whether a same-day order was placed after noon achieved the same validation accuracy as XGBoost. The ANN also began to overfit, and early stopping restored the weights from the epoch with the lowest validation loss.

This taught me that improving the features and understanding the problem can matter more than trying another model. The best model's recall for late deliveries was only about 57%, so accuracy alone does not tell the whole story.

## Run the notebook

1. Open `supplychain_prediction.ipynb` in Google Colab.
2. Obtain the DataCo Supply Chain CSV separately and name it `DataCoSupplyChainDataset.csv`.
3. Upload the CSV through Colab's Files panel, or place it in `MyDrive/SupplyChainAI/` in Google Drive.
4. Run the notebook from top to bottom, starting with the imports and Drive mount. CatBoost installation is included in the notebook.

The notebook uses Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost, CatBoost, TensorFlow/Keras and joblib.

## Limitations and next steps

This is a learning project, not a production delivery prediction system. The final test split is reserved but has not been evaluated in this notebook. The data is at order-item level, so a future split should keep items from the same order together. Canceled shipments are also not separated from other non-late records in this version.

I would like to explore additional features that are genuinely available before delivery, evaluate the model on unseen orders, and improve recall without relying on information that leaks the target.
