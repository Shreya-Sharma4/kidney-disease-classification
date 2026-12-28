from ml.data_ingestion.load_data import DataIngestion
from ml.eda.analysis import EDA
from ml.preprocessing.feature_engineering import FeatureEngineering
from ml.preprocessing.data_preprocessing import DataPreprocessing
from ml.training.train_test_split import DataSplitter
from ml.training.model_trainer import ModelTrainer
from ml.evaluation.model_evaluation import ModelEvaluation
from ml.evaluation.cross_validation import ModelCrossValidation
from ml.evaluation.model_comparison import ModelComparison
from ml.model_saving.model_saver import ModelSaver

data_ingestion = DataIngestion()
df = data_ingestion.load_data()

# Exploratory Data Analysis
eda = EDA(df)
eda_results = eda.analyze_data()

# Feature Engineering
feature_engineering = FeatureEngineering(df)
X, y = feature_engineering.transform_data()

# Create preprocessing pipeline
data_preprocessing = DataPreprocessing(X)
preprocessor = data_preprocessing.create_preprocessor()

# Train-Test Split
data_splitter = DataSplitter(X, y)

X_train, X_test, y_train, y_test = data_splitter.split_data()

cross_validation = ModelCrossValidation(
    X_train,
    y_train,
    preprocessor
)

cv_results = cross_validation.evaluate_models()

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


model_trainer = ModelTrainer(X_train_processed, y_train)

logistic_model = model_trainer.train_logistic_regression()


model_evaluation = ModelEvaluation(
    logistic_model,
    X_test_processed,
    y_test,
    "Logistic Regression"
)

logistic_accuracy = model_evaluation.evaluate_model()


knn_model = model_trainer.train_knn()

knn_evaluation = ModelEvaluation(
    knn_model,
    X_test_processed,
    y_test,
    "KNN"
)

knn_accuracy = knn_evaluation.evaluate_model()


naive_bayes_model = model_trainer.train_naive_bayes()

naive_bayes_evaluation = ModelEvaluation(
    naive_bayes_model,
    X_test_processed,
    y_test,
    "Naive Bayes"
)

naive_bayes_accuracy = naive_bayes_evaluation.evaluate_model()

decision_tree_model = model_trainer.train_decision_tree()

decision_tree_evaluation = ModelEvaluation(
    decision_tree_model,
    X_test_processed,
    y_test,
    "Decision Tree"
)

decision_tree_accuracy = decision_tree_evaluation.evaluate_model()

random_forest_model = model_trainer.train_random_forest()

random_forest_evaluation = ModelEvaluation(
    random_forest_model,
    X_test_processed,
    y_test,
    "Random Forest"
)

random_forest_accuracy = random_forest_evaluation.evaluate_model()

svm_model = model_trainer.train_svm()

svm_evaluation = ModelEvaluation(
    svm_model,
    X_test_processed,
    y_test,
    "SVM"
)

svm_accuracy = svm_evaluation.evaluate_model()



xgboost_model = model_trainer.train_xgboost()

xgboost_evaluation = ModelEvaluation(
    xgboost_model,
    X_test_processed,
    y_test,
    "XGBoost"
)

xgboost_accuracy = xgboost_evaluation.evaluate_model()


voting_model = model_trainer.train_voting_ensemble()

voting_evaluation = ModelEvaluation(
    voting_model,
    X_test_processed,
    y_test,
    "Voting Ensemble"
)

voting_accuracy = voting_evaluation.evaluate_model()

stacking_model = model_trainer.train_stacking_ensemble()

stacking_evaluation = ModelEvaluation(
    stacking_model,
    X_test_processed,
    y_test,
    "Stacking Ensemble"
)

stacking_accuracy = stacking_evaluation.evaluate_model()

models = {
    "Logistic Regression": logistic_model,
    "KNN": knn_model,
    "Naive Bayes": naive_bayes_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model,
    "SVM": svm_model,
    "XGBoost": xgboost_model,
    "Voting Ensemble": voting_model,
    "Stacking Ensemble": stacking_model
}

model_comparison = ModelComparison(
    models,
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor,
    cv_results
)

comparison_results = model_comparison.compare_models()

# Save all trained models and preprocessing pipeline
model_saver = ModelSaver(models, preprocessor)
saved_paths = model_saver.save_models()