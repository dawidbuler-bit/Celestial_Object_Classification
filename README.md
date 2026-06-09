# Celestial Object Classification: Stars, Galaxies, and Quasars

## Project Overview
This Data Science project focuses on classifying celestial bodies into three categories: **Stars, Galaxies, and Quasars** based on their spectral characteristics. The goal was to build, optimize, and compare machine learning models (Random Forest) and deep learning models (Multi-Layer Perceptron) using photometric data.

## Dataset
The dataset originates from the **Sloan Digital Sky Survey (SDSS)**. It contains features such as:
* **Photometric filters (u, g, r, i, z):** Representing the response of different bands of the electromagnetic spectrum.
* **Redshift:** A critical metric indicating the velocity at which an object is moving away from the observer, strongly correlated with distance.

## Project Structure
The analysis is divided into three sequential Jupyter Notebooks:

1. **`data_analysis.ipynb` (EDA & Feature Engineering)**
   * Data cleaning and dropping irrelevant metadata (IDs, camera runs).
   * Designing new physical features: `hotter_temperature` (u-g) and `cooler_temperature` (g-r).
   * 3D visualization of the spatial distribution of objects using Cartesian coordinates.

2. **`machine_learning.ipynb` (Random Forest Model)**
   * Training a baseline ensemble model.
   * Evaluating Feature Importance (revealing `redshift` and engineered temperature metrics as dominant predictors).
   * Performing Feature Selection (dropping highly collinear bands like 'u', 'g') to achieve an optimized model accuracy of **97.90%**.

3. **`multi_layer_conception.ipynb` (Neural Network / MLP)**
   * Implementing a Multi-Layer Perceptron approach.
   * Applying `StandardScaler` to ensure optimal gradient descent convergence.
   * Analyzing the learning curve (Loss Curve) and final model evaluation.

## Key Insights
* **Feature Engineering matters:** Deriving temperature indices (`hotter_temperature` and `cooler_temperature`) provided the models with better context than raw photometric bands alone.
* **Simplifying the model:** Removing redundant features ('u' and 'g' bands) from the Random Forest model actually improved/maintained performance by reducing multicollinearity.

## How to Run the Project
1. Clone this repository to your local machine.
2. Ensure you have Python installed (3.8+ recommended).
3. Install the required dependencies using the `requirements.txt` file:
   ```bash
   pip install -r requirements.txt