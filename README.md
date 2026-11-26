# Potato_blight_prediction
Data and code for potato blight prediction based on UAV imaging data and machine learning (ML).

The aim of this analysis was to use UAV-derived multispectral vegetation indices (VIs) and canopy cover metrics to compare various ML algorithms for late blight prediction in potato. Prediction was performed on both four-class (healthy, mild, moderate, severe) and binary (healthy vs diseased, healthy vs severe) disease scoring data.

#### QGIS
[QGIS](https://qgis.org) was used to analyse multispectral images and generate VIs and canopy cover metrics.

[QGIS_methods/](https://github.com/JBosan/Potato_blight_prediction/tree/main/QGIS_methods) provides a overview powerpoint + full summary notes for the methods used during QGIS analysis.

[QGIS_data/](https://github.com/JBosan/Potato_blight_prediction/tree/main/QGIS_data) provides all the data generated in QGIS, namely the full stats for all VIs and canopy cover metrics.

#### ML
ML was performed using the [scikit-learn](https://scikit-learn.org/stable/) Python package.

[ML_scripts/](https://github.com/JBosan/Potato_blight_prediction/tree/main/ML_scripts) gives the python scripts used to create all optimised models. Note these were submitted to the [BlueBear HPC](https://docs.bear.bham.ac.uk/bluebear/) at University of Birmingham to reduce computation time.

[ML_data/](https://github.com/JBosan/Potato_blight_prediction/tree/main/ML_data) provides the train and test splits used to optimise and evaluate ML models.

#### Models
Optimised models are provided in the [models/](https://github.com/JBosan/Potato_blight_prediction/tree/main/models) folder. For each model the following is provided:

- A joblib file containing the optimal model
- A csv containing the full GridSearchCV results
- A txt file with model metadata including optimal hyperparameters

#### Stats and Disease Data
The [stats_disease_data/](https://github.com/JBosan/Potato_blight_prediction/tree/main/stats_disease_data) folder provides full disease scoring and variety data. It also contains processed files produced with the [csv_preprocessing.Rmd](https://github.com/JBosan/Potato_blight_prediction/blob/main/csv_preprocessing.Rmd) file which was used to merge VIs and canopy cover metrics with disease data for subsequent analysis

#### Classification
Four ML models were trained for disease classification: Support-vector classifier (SVC), Random-forest (RF), K-nearest neighbours (KNN), and [XGBoost](https://xgboost.readthedocs.io/en/stable/).

Initial four-class data visualisation and model evaluation (for four-class and binary models) was performed in the Jupyter notebook [main_disease_classification_pipeline.ipynb](https://github.com/JBosan/Potato_blight_prediction/blob/main/main_disease_classification_pipeline.ipynb)

[binary_disease_classification.ipynb](https://github.com/JBosan/Potato_blight_prediction/blob/main/binary_disease_classification.ipynb) gives code for classification with the binary data, including data visualisation and classification pre-processing

#### Clustering and oversampling
Clustering was performed with K-means and PCA. Oversampling was primarily performed using the [imbalanced-learn](https://imbalanced-learn.org/stable/index.html) Python package and the [SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html) algorithm (other algorithms were assessed but not used in ML). The relevant code for this is provided in [clustering_oversampling.ipynb](https://github.com/JBosan/Potato_blight_prediction/blob/main/clustering_oversampling.ipynb)

#### output
The [output/](https://github.com/JBosan/Potato_blight_prediction/tree/main/output) folder provides the results of all analyses
