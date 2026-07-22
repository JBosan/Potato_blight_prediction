#!/usr/bin/env python

############
#LOAD MODULES
#############

#needed to load modules from virtual env on bear
import os
from pathlib import Path
import sys
venv_dir = f'/rds/projects/l/leachlj-potato-qtl-project/JackB/my-virtual-env-icelake'  # edit this line to match the venv directory format
venv_site_pkgs = Path(venv_dir) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
if venv_site_pkgs.exists():
    sys.path.insert(0, str(venv_site_pkgs))
else:
    print(f"Path '{venv_site_pkgs}' not found. Check that it exists.")

import pandas as pd #data loading/processing
import numpy as np #maths
import sklearn as sk #machine learning etc
import imblearn as imb #for imbalanced ML/oversampling
import joblib #for saving models
import pyarrow #for save train test data with parquet
import xgboost as xgb #for xgboost model

#####################
#SET WORKING DIRECTORY
#####################

os.chdir("/rds/projects/l/leachlj-potato-qtl-project/JackB/Imaging_project")

####################
#LOAD DATA AND PREP
####################

#set train and test data to binary disease classes at flight 2
train = pd.read_parquet("ML_data/healthy_severe_f2_train.parquet")
test = pd.read_parquet("ML_data/healthy_severe_f2_test.parquet")

X_train = train.drop("Disease_Score", axis=1)
y_train = train["Disease_Score"]

X_test = test.drop("Disease_Score", axis=1)
y_test = test["Disease_Score"]

#we are only using mean VIs + canopy cover for initial model
numeric_features = [
    "NDVI_mean", 
    "RDVI_mean", 
    "GNDVI_mean", 
    "NDRE_mean", 
    "PVR_mean",
    "EVI2_mean", 
    "TVI_mean", 
    "TCARI_OSAVI_mean", 
    "Canopy_Cover_mean"
]

############################################
#SET-UP PREPROCESSING AND FEATURE SELECTION
###########################################

# --- set up preprocessing pipeline ---
#scaling of VIs is not technically needed for tree based methods (random forest, xgboost, etc) but is included for consistent comparison between models, 
#as is the case with the sklearn examples e.g., see https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html

preprocessing = sk.compose.ColumnTransformer(transformers = [("num",
                                                              sk.preprocessing.StandardScaler(), #scale mean VIs + canopy cover
                                                              numeric_features)])

# --- set up feature selection ---
#used to select features to achieve optimal ML model. Used SelectKBest to select k features out of the full feature set. Use mutual_info_classif as score function as doesnt assume 
#normality, can predict categorical data (disease scores), captures non-linear relationships, is stable for a small number of features and is model agnostic
feature_select = sk.feature_selection.SelectKBest(score_func = sk.feature_selection.mutual_info_classif)

##########################
#SET-UP SMOTE OVERSAMPLING
##########################

# --- set up smote algorithm --- 
#used for oversampling to balance data. sampling_strategy='auto' means resample all classes but the majority class
smote = imb.over_sampling.SMOTE(random_state=123, sampling_strategy='auto')

##########
#XGBoost
#########

#xgb pipeline, note scaling is not required for XGBoost as tree-based method like random forest
#note need to use Pipeline from imbalance learn not scikit-learn to add smote
SMOTE_xgb_pipeline = imb.pipeline.Pipeline([("smote", smote), #apply SMOTE oversampling,
                                            ("preprocess", preprocessing), #apply preprocessing
                                            ("feature_selection", feature_select), #apply feature selection
                                            ('xgb', xgb.XGBClassifier(random_state=123))]) #run xgb    

#set up parameter grid
param_grid = {

    "smote__k_neighbors": [3, 5, 7, 10], #number of nearest neighbours to use in SMOTE algorithm
    
    "feature_selection__k": [3,5,7,9,"all"], #select k best features during feature selection
    
    "xgb__booster": ["gbtree"], #tree boosting algorithm to use, have just used default as fastest.

    # tree complexity
    "xgb__max_depth": [3, 5, 7], #max tree depth (i.e. number of levels)

    # learning rate
    "xgb__eta": [0.05, 0.1, 0.3], #Lower = more conservative, less overfitting, more trees needed

    # model size
    "xgb__n_estimators": [200, 400], #number of trees/boosting rounds

    # split behaviour
    "xgb__min_child_weight": [1, 5], #min sum of instance weights needed to continue spliting leaf node, Higher = more conservative, fewer splits.

    # sampling settings
    "xgb__subsample": [0.75, 1.0], #randomly sample this proportion of the training data prior to growing trees, can limit overfitting
    "xgb__colsample_bytree": [0.75, 1.0], #proportion of columns to subsample when constructing each tree

    # regularisation
    "xgb__gamma": [0, 1], #minimum loss reduction required to split a leaf node, Higher = more conservative (prunes more).
    "xgb__lambda": [0, 1], #l2 regularization, larger value = more conservative, Usually helps prevent overfitting
    "xgb__alpha": [0, 1], #l1 regularization, larger value = more conservative, Useful when features may be redundant

    # fast tree builder
    "xgb__tree_method": ["hist"] #tree construction algorithm in XGboost, have used default as fastest 
}

#set up grid search CV
grid_search = sk.model_selection.GridSearchCV(SMOTE_xgb_pipeline, 
                              param_grid, #parameters to optimise
                              cv=5, #5-fold validation
                              scoring='f1_macro', #used as imbalanced data and accurately predicting the minority classes (disease) is the aim, macro average as need per class measure
                              refit=True, #run best model at end of search, allows prediction directly from grid search and saving of model for reuse
                              n_jobs=8) #matches number of tasks/cores requested in HPC to allow multithreading
#run grid search cv
SMOTE_xgb_grid_search = grid_search.fit(X_train, y_train)

#save full grid search results as csv
SMOTE_xgb_grid_search_results = pd.DataFrame(SMOTE_xgb_grid_search.cv_results_)
SMOTE_xgb_grid_search_results.to_csv("models/SMOTE_healthy_severe_xgb_grid_search_results.csv")

#extract feature selection metadata i.e. the features selected 
feature_names = SMOTE_xgb_grid_search.best_estimator_.named_steps["preprocess"].get_feature_names_out() #get all feature names after preprocessing
mask = SMOTE_xgb_grid_search.best_estimator_.named_steps["feature_selection"].get_support() #get boolean mask of selected features
selected_features = feature_names[mask] #get selected feature names
n_selected_features = len(selected_features) #get number of selected features

#extract model metadata
best_params = SMOTE_xgb_grid_search.best_params_
best_index = SMOTE_xgb_grid_search.best_index_
best_score = SMOTE_xgb_grid_search.best_score_
scorer_name = SMOTE_xgb_grid_search.scorer_
n_splits = SMOTE_xgb_grid_search.cv
n_param_combinations = len(SMOTE_xgb_grid_search.cv_results_["params"])

#save key metadata in single text file
with open("models/SMOTE_healthy_severe_xgb_optimisation_metadata.txt", "w") as f:

    f.write("=== K BEST FEATURE SELECTION SUMMARY ===\n\n")

    f.write("Number of Selected Features (K):\n")
    f.write(f"  {n_selected_features}\n")

    f.write("Selected Features:\n")
    f.write(f"  {selected_features}\n")

    f.write("=== XGBoost GRID SEARCH SUMMARY ===\n\n")
    
    f.write("Best Parameters:\n")
    for key, value in best_params.items():
        f.write(f"  {key}: {value}\n")
    
    f.write("\nBest Index:\n")
    f.write(f"  {best_index}\n")
    
    f.write("\nBest Score (CV mean score):\n")
    f.write(f"  {best_score}\n")
    
    f.write("\nScorer Used:\n")
    f.write(f"  {scorer_name}\n")
    
    f.write("\nNumber of CV Splits:\n")
    f.write(f"  {n_splits}\n")
    
    f.write("\nNumber of Parameter Combinations Tested:\n")
    f.write(f"  {n_param_combinations}\n")

#save best model
joblib.dump(SMOTE_xgb_grid_search.best_estimator_, "models/SMOTE_healthy_severe_xgb_model.joblib")