from ml.data_ingestion.load_data import DataIngestion
from ml.eda.analysis import EDA
from ml.preprocessing.feature_engineering import FeatureEngineering
from ml.preprocessing.data_preprocessing import DataPreprocessing
from ml.training.train_test_split import DataSplitter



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

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)