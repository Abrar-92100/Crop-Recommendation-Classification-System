!mamba install pandas numpy matplotlib seaborn scikit-learn

!mamba install pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Importing the required libraries for the Crop Recommendation project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully!")

# Loading the crop recommendation dataset

df = pd.read_csv("Crop_recommendation1.csv")

print("Dataset loaded successfully!")
df.head()

# Exploring the dataset structure and checking data quality

print("Dataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
df.describe()

# Visualizing the distribution of crop types

plt.figure(figsize=(14, 6))

sns.countplot(
    data=df,
    x='label',
    order=df['label'].value_counts().index
)

plt.title('Distribution of Crop Types')
plt.xlabel('Crop Type')
plt.ylabel('Number of Samples')
plt.xticks(rotation=90)

plt.tight_layout()
plt.savefig('crop_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# Analyzing correlations between numerical features

plt.figure(figsize=(10, 8))

correlation = df.drop(columns=['label']).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# Preparing features and target variable for machine learning

X = df.drop('label', axis=1)
y = df['label']

print("Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

print("\nNumber of Features:", X.shape[1])
print("Number of Crop Classes:", y.nunique())

# Splitting the dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("Training Labels Shape:", y_train.shape)
print("Testing Labels Shape:", y_test.shape)

# Training the Decision Tree classification model

dt_model = DecisionTreeClassifier(
    criterion='gini',
    random_state=42
)

dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("Decision Tree Model Results")
print("---------------------------")
print("Training Accuracy:", dt_model.score(X_train, y_train))
print("Testing Accuracy:", dt_accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))

# Training the K-Nearest Neighbors classification model

knn_model = KNeighborsClassifier(n_neighbors=3)

knn_model.fit(X_train, y_train)

y_pred_knn = knn_model.predict(X_test)

knn_accuracy = accuracy_score(y_test, y_pred_knn)

print("KNN Model Results")
print("-----------------")
print("Training Accuracy:", knn_model.score(X_train, y_train))
print("Testing Accuracy:", knn_accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_knn))

# Evaluating the KNN model using cross-validation

knn_cv_scores = cross_val_score(
    knn_model,
    X_train,
    y_train,
    cv=5,
    scoring='accuracy'
)

print("KNN Cross-Validation Scores:")
print(knn_cv_scores)

print("\nMean Cross-Validation Accuracy:", knn_cv_scores.mean())
print("Standard Deviation:", knn_cv_scores.std())

# Comparing the performance of Decision Tree and KNN models

model_comparison = pd.DataFrame({
    'Model': ['Decision Tree', 'KNN'],
    'Training Accuracy': [
        dt_model.score(X_train, y_train),
        knn_model.score(X_train, y_train)
    ],
    'Testing Accuracy': [
        dt_accuracy,
        knn_accuracy
    ]
})

print("Model Performance Comparison:")
print(model_comparison)

# Visualizing the accuracy comparison between Decision Tree and KNN

model_comparison.set_index('Model').plot(
    kind='bar',
    figsize=(10, 6),
    width=0.7
)

plt.title('Model Accuracy Comparison')
plt.xlabel('Machine Learning Models')
plt.ylabel('Accuracy')
plt.ylim(0.90, 1.02)
plt.xticks(rotation=0)
plt.legend(title='Accuracy Type')
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('model_accuracy_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualizing confusion matrices for both classification models

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# Decision Tree Confusion Matrix
dt_cm = confusion_matrix(y_test, y_pred_dt)

sns.heatmap(
    dt_cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=dt_model.classes_,
    yticklabels=dt_model.classes_,
    ax=axes[0]
)

axes[0].set_title('Decision Tree Confusion Matrix')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('Actual Label')
axes[0].tick_params(axis='x', rotation=90)
axes[0].tick_params(axis='y', rotation=0)

# KNN Confusion Matrix
knn_cm = confusion_matrix(y_test, y_pred_knn)

sns.heatmap(
    knn_cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=knn_model.classes_,
    yticklabels=knn_model.classes_,
    ax=axes[1]
)

axes[1].set_title('KNN Confusion Matrix')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('Actual Label')
axes[1].tick_params(axis='x', rotation=90)
axes[1].tick_params(axis='y', rotation=0)

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()



# Finding the best K value for the KNN classification model

k_values = range(1, 16)
k_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(
        knn,
        X_train,
        y_train,
        cv=5,
        scoring='accuracy'
    )
    k_scores.append(scores.mean())

best_k = k_values[np.argmax(k_scores)]
best_score = max(k_scores)

print("Best K Value:", best_k)
print("Best Cross-Validation Accuracy:", best_score)

# Visualizing KNN accuracy for different K values

plt.figure(figsize=(10, 6))

plt.plot(
    list(k_values),
    k_scores,
    marker='o',
    linestyle='-'
)

plt.scatter(
    best_k,
    best_score,
    color='red',
    s=100,
    label=f'Best K = {best_k}'
)

plt.title('KNN Accuracy for Different K Values')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Cross-Validation Accuracy')
plt.xticks(list(k_values))
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('knn_accuracy_for_different_k.png', dpi=300, bbox_inches='tight')
plt.show()

# Building and evaluating the final KNN model using the best K value

final_knn_model = KNeighborsClassifier(n_neighbors=best_k)

final_knn_model.fit(X_train, y_train)

final_predictions = final_knn_model.predict(X_test)

final_accuracy = accuracy_score(y_test, final_predictions)

print("Final KNN Model Results")
print("-----------------------")
print("Best K Value:", best_k)
print("Training Accuracy:", final_knn_model.score(X_train, y_train))
print("Testing Accuracy:", final_accuracy)

print("\nFinal Classification Report:")
print(classification_report(y_test, final_predictions))

# Saving the final trained KNN model

import pickle

with open('crop_recommendation_model.pkl', 'wb') as file:
    pickle.dump(final_knn_model, file)

print("Final KNN model saved successfully!")

# Saving model comparison results to a CSV file

model_comparison.to_csv('crop_model_comparison.csv', index=False)

print("Model comparison results saved successfully!")

# Saving the final classification report as a CSV file

report = classification_report(
    y_test,
    final_predictions,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv('crop_classification_report.csv')

print("Classification report saved successfully!")

# Testing the final model with new input data

new_data = pd.DataFrame({
    'N': [90],
    'P': [42],
    'K': [43],
    'temperature': [21.0],
    'humidity': [82.0],
    'ph': [6.5],
    'rainfall': [202.0]
})

prediction = final_knn_model.predict(new_data)

print("Crop Recommendation:", prediction[0])

# Displaying the final summary of the Crop Recommendation project

print("CROP RECOMMENDATION CLASSIFICATION SYSTEM")
print("=" * 45)

print("Dataset Size:", df.shape)
print("Number of Features:", X.shape[1])
print("Number of Crop Classes:", y.nunique())

print("\nModel Performance:")
print("Decision Tree Accuracy:", round(dt_accuracy * 100, 2), "%")
print("KNN Accuracy:", round(knn_accuracy * 100, 2), "%")

print("\nBest Model: K-Nearest Neighbors")
print("Best K Value:", best_k)
print("Final Testing Accuracy:", round(final_accuracy * 100, 2), "%")

print("\nSample Prediction:", prediction[0])

print("\nProject completed successfully!")

from IPython.display import FileLink, display
display(FileLink('crop_recommendation_model.pkl'))

import os
print(os.path.exists('crop_recommendation_model.pkl'))

import matplotlib.pyplot as plt

# Display each numerical feature in a separate boxplot
features = df.drop('label', axis=1).columns

fig, axes = plt.subplots(1, 7, figsize=(16, 6))

for i, feature in enumerate(features):
    axes[i].boxplot(df[feature], patch_artist=True)
    axes[i].set_title(feature)
    axes[i].grid(False)

plt.suptitle('Boxplots of Numerical Features', fontsize=14)
plt.tight_layout()
plt.savefig('feature_boxplots.png', dpi=300, bbox_inches='tight')
plt.show()

# Find the best Decision Tree depth using 5-fold cross-validation
depth_values = range(1, 16)
depth_scores = []

for depth in depth_values:
    model = DecisionTreeClassifier(
        criterion='gini',
        max_depth=depth,
        random_state=42
    )
    scores = cross_val_score(model, X_train, y_train, cv=5)
    depth_scores.append(scores.mean())

best_depth = depth_values[np.argmax(depth_scores)]

plt.figure(figsize=(9, 5))
plt.plot(depth_values, depth_scores, marker='o')
plt.axvline(best_depth, color='red', linestyle='--',
            label=f'Best max_depth = {best_depth}')
plt.xlabel('max_depth')
plt.ylabel('5-fold CV Accuracy')
plt.title('Decision Tree Accuracy for Different Depths')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('decision_tree_depth_accuracy.png', dpi=300, bbox_inches='tight')
plt.show()

print("Best max_depth:", best_depth)
print("Best CV Accuracy:", max(depth_scores))

from sklearn.tree import plot_tree

# Visualize the trained Decision Tree
plt.figure(figsize=(24, 12))

plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=dt_model.classes_,
    filled=True,
    rounded=True,
    max_depth=4,
    fontsize=8
)

plt.title('Decision Tree Visualization')
plt.savefig('decision_tree_structure.png', dpi=300, bbox_inches='tight')
plt.show()

# Compare KNN training, testing, and cross-validation accuracy
k_values = range(1, 16)
train_scores = []
test_scores = []
cv_scores = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    train_scores.append(model.score(X_train, y_train))
    test_scores.append(model.score(X_test, y_test))

    scores = cross_val_score(model, X_train, y_train, cv=5)
    cv_scores.append(scores.mean())

plt.figure(figsize=(10, 6))

plt.plot(k_values, cv_scores, marker='o', label='CV Accuracy')
plt.plot(k_values, test_scores, marker='s', linestyle='--', label='Test Accuracy')
plt.plot(k_values, train_scores, marker='^', linestyle=':', label='Training Accuracy')

plt.axvline(3, color='red', linestyle='--', label='Selected K = 3')

plt.xlabel('K (Number of Neighbours)')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy for Different K Values')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig('knn_accuracy_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

from IPython.display import display, FileLink

display(FileLink('CROP-RECOMMENDATION.ipynb'))



from IPython.display import display, FileLink

display(FileLink('CROP-RECOMMENDATION.ipynb'))

from IPython.display import HTML, display

display(HTML("""
<a href="CROP-RECOMMENDATION.ipynb"
   download="CROP-RECOMMENDATION.ipynb">
   Download Notebook
</a>
"""))



