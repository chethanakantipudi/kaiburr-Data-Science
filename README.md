# Task 5: Consumer Complaint Text Classification

## Overview
A machine learning project that classifies consumer complaints from the CFPB Consumer Complaint Database into 4 categories using natural language processing and supervised learning techniques.

## Dataset
- **Source**: [Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database](https://catalog.data.gov/dataset/consumer-complaint-database)
- **Size**: ~6.6 GB CSV file with 547,807 processed complaint records
- **Target Classes**:
  - 0: Credit reporting, repair, or other
  - 1: Debt collection  
  - 2: Consumer Loan
  - 3: Mortgage

## Project Structure
consumer-complaint-classification/
├── consumer_complaint_classification.ipynb # Main Jupyter notebook
├── README.md # This file
└── requirements.txt # Dependencies


## Implementation Steps

### 1. Exploratory Data Analysis (EDA) & Feature Engineering
- Data loading using chunked processing for memory efficiency
- Missing value analysis and data cleaning
- Class distribution analysis revealing significant imbalance:
  - Class 1 (Debt collection): 371,899 samples
  - Class 3 (Mortgage): 134,860 samples  
  - Class 0 (Credit reporting): 31,587 samples
  - Class 2 (Consumer Loan): 9,461 samples
- Target mapping from product categories to numeric labels

### 2. Text Pre-Processing
- Text normalization (lowercase conversion)
- Punctuation and special character removal
- Whitespace standardization
- Optional: Stop word removal and stemming

### 3. Data Balancing
- Applied oversampling using sklearn.utils.resample
- Balanced all classes to equal representation for fair model training
- Final balanced dataset: ~1.5M samples (371K per class)

### 4. Feature Extraction
- **HashingVectorizer** for scalable text vectorization
- N-gram features (unigrams + bigrams)
- Feature dimension: 2^18 (262,144 features)
- Memory-efficient approach suitable for large datasets

### 5. Model Selection & Training
Two classification models evaluated:
- **SGDClassifier** (Logistic Regression with stochastic gradient descent)
- **MultinomialNB** (Multinomial Naive Bayes)

### 6. Model Evaluation & Comparison
- 80/20 train-validation split with stratification
- Metrics: Precision, Recall, F1-score, Accuracy
- Classification reports and confusion matrices
- SGDClassifier achieved superior performance across all metrics

### 7. Prediction Pipeline
- Real-time complaint classification
- Text preprocessing and vectorization
- Model prediction with confidence scores

## Key Findings
- **Class Imbalance**: Major challenge requiring data balancing techniques
- **SGDClassifier Performance**: Better suited for high-dimensional sparse text data
- **Feature Engineering**: Bigram features improved classification accuracy
- **Memory Optimization**: Chunked processing enabled full dataset utilization in Google Colab

## Technologies Used
- **Python**: Primary programming language
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning pipeline
- **numpy**: Numerical computing
- **re**: Regular expressions for text cleaning
- **Google Colab**: Development environment

## How to Run

### Prerequisites
pip install pandas scikit-learn numpy matplotlib seaborn


### Execution
1. Open the Jupyter notebook in Google Colab
2. Download the dataset:

!wget https://files.consumerfinance.gov/ccdb/complaints.csv.zip
!unzip complaints.csv.zip

3. Run all cells sequentially
4. The notebook handles memory management automatically through chunking

### Sample Prediction
sample_complaint = "I keep getting calls about a loan that isn't mine."
prediction = model.predict([sample_complaint])
print(f"Predicted class: {prediction}")


## Results
- **Accuracy**: ~90% on validation set after balancing
- **Memory Efficiency**: Successfully processed 6.6GB dataset in 12GB Colab RAM
- **Scalability**: Pipeline handles large-scale text classification tasks
- **Real-world Application**: Ready for deployment in customer service automation

## Future Improvements
- Deep learning models (BERT, RoBERTa) for better semantic understanding
- Advanced preprocessing (lemmatization, named entity recognition)
- Ensemble methods combining multiple algorithms
- Real-time streaming classification pipeline
- Web API deployment for production use

