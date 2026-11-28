# Breast Cancer Prediction Using Structural & Shape Features

This project predicts whether breast tumors are benign or malignant using structural and morphological cell nuclei data.

## Project Workflow

1. **Data Preprocessing:** Cleaned, formatted, and prepared the raw dataset for modeling.
2. **Train-Test Split:** Partitioned the dataset into dedicated training and testing sets to evaluate generalization on unseen data.
3. **Model Implementation:**
   * **Custom ANN:** Built an Artificial Neural Network from scratch using an object-oriented class structure.
   * **Ensemble Learning:** Implemented XGBoost, AdaBoost, and a Majority Voting classifier to boost predictive stability and accuracy.
4. **Evaluation:** Benchmarked all models on the test set using a Confusion Matrix, Accuracy, F1 Score (the harmonic mean of precision and recall), and ROC-AUC curves.

## Model Comparison

The `Comparison_of_algorithms` file visualizes the ROC-AUC curves and confusion matrices across all classifiers, highlighting which algorithm is best suited for the breast cancer dataset.

## Prerequisites & Installation

Make sure you have **Python 3.x** installed, then install the required libraries using `pip`:

To run the code, you can use Spyder IDE, PyCharm, JupyterLab, or Google Colab.

> [!WARNING]
> All algorithm scripts and the `.csv` dataset file must be located in the **same folder**; otherwise, the code will raise an error.
