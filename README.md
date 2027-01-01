# Crop Recommendation Classification System

## Project Overview
The Crop Recommendation Classification System is a machine learning project that predicts the most suitable crop to grow based on soil and environmental conditions.

The system uses classification algorithms to analyze agricultural data and recommend one of 22 crop types.

## Dataset
The dataset contains 2,200 records and 8 columns.

**Input Features:**
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- pH
- Rainfall

**Target:** Crop Label

## Machine Learning Models
Two classification models were implemented and evaluated:

- Decision Tree Classifier
- K-Nearest Neighbors (KNN)

KNN with K = 3 was selected as the final model based on its cross-validation performance.

## Model Performance

| Model | Training Accuracy | Testing Accuracy |
|---|---:|---:|
| Decision Tree | 100% | 97.95% |
| KNN (K=3) | 98.92% | 97.95% |

**Selected Model:** K-Nearest Neighbors (KNN)

**Final Testing Accuracy:** 97.95%

## Visualizations
The project includes the following visualizations:

1. Crop Distribution
2. Correlation Heatmap
3. Model Accuracy Comparison
4. Confusion Matrix
5. KNN Accuracy for Different K Values
6. Feature Boxplots
7. Decision Tree Depth Accuracy
8. Decision Tree Structure
9. KNN Accuracy Comparison

## Project Files
- `CROP-RECOMMENDATION-CLEAN.ipynb` – Jupyter Notebook containing the project code.
- `Crop_recommendation1.csv` – Dataset.
- `crop_recommendation_model.pkl` – Saved trained model.
- `crop_classification_report.csv` – Classification report.
- `crop_model_comparison.csv` – Model performance comparison.
- PNG files – Project visualizations.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## How to Run
1. Download or clone this repository.
2. Install the required Python libraries.
3. Open `CROP-RECOMMENDATION-CLEAN.ipynb` using Jupyter Notebook.
4. Run the notebook cells to explore the dataset, train the models, and evaluate their performance.

## Kaggle Crop recommendation link: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

## Author
**Abrar Al Maashari**

Computer Science Student | Software Technology

Middle East College – Oman
