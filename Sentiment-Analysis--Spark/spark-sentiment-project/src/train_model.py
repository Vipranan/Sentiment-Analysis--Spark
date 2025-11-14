# This is the main script for training our sentiment model.
# It will load the data from the /data folder
# and save the trained model to the /models folder.

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import HashingTF, IDF, Tokenizer, StopWordsRemover
from pyspark.sql.functions import col, regexp_replace
from pyspark.sql.types import DoubleType
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import pyspark.sql.functions as F # Import this for the 'lower' function

def main():
    print("Starting Spark session...")
    spark = SparkSession.builder \
        .appName("SentimentModelTraining") \
        .master("local[*]") \
        .config("spark.sql.parquet.compression.codec", "uncompressed") \
        .config("spark.driver.memory", "10g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    # --- 1. Load Data ---
    # We are now loading from the 'data/' folder
    data_path = "data/sentiment140.csv"
    print(f"Loading data from {data_path}...")
    
    try:
        df = spark.read \
            .format("csv") \
            .option("encoding", "ISO-8859-1") \
            .load(data_path) \
            .toDF("label_raw", "id", "date", "query", "user", "text")
    except Exception as e:
        print("="*50)
        print(f"Error loading file: {e}")
        print(f"Please make sure you have downloaded 'sentiment140.csv'")
        print(f"and placed it in the 'data/' folder.")
        print("="*50)
        spark.stop()
        return

    print("Data loaded successfully.")

    # --- 2. Prepare and Clean Data ---
    print("Cleaning and preparing data...")
    
    # A) Select only the columns we need
    data = df.select("label_raw", "text")
    
    # B) Create the final 'label' column (0.0 for Negative, 1.0 for Positive)
    data = data.withColumn(
        "label", 
        (col("label_raw").cast(DoubleType()) / 4.0)
    )
    
    # C) Text Cleaning
    data = data.withColumn("text_cleaned", 
        regexp_replace("text", r"http\S+", "")       # Remove URLs
    )
    data = data.withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"@\w+", "")   # Remove user mentions
    )
    data = data.withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"[\p{Punct}]", "") # Remove punctuation
    )
    data = data.withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"\d+", "")    # Remove numbers
    )
    data = data.withColumn("text_cleaned",
        F.lower(col("text_cleaned"))                     # Convert to lowercase
    )
    
    # D) Select the final, clean columns
    clean_data = data.select(
        "label", 
        col("text_cleaned").alias("text") # Rename for the pipeline
    ).na.drop() # Drop any rows that became empty

    print("Data cleaning complete.")
    
    # --- 3. Define the ML Pipeline ---
    print("Building the ML pipeline...")
    
    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    remover = StopWordsRemover(inputCol="words", outputCol="filteredWords")
    # More features for a bigger dataset
    hashingTF = HashingTF(inputCol="filteredWords", outputCol="rawFeatures", numFeatures=20000)
    idf = IDF(inputCol="rawFeatures", outputCol="features")
    lr = LogisticRegression(labelCol="label", featuresCol="features")

    pipeline = Pipeline(stages=[tokenizer, remover, hashingTF, idf, lr])

    # --- 4. Train and Evaluate the Model ---
    
    # Split data: 80% for training, 20% for testing
    (trainingData, testData) = clean_data.randomSplit([0.8, 0.2], seed=1234)
    
    print("Starting model training... This is the long part!")
    # This will take a few minutes on your M1.
    model = pipeline.fit(trainingData)
    print("Training complete.")

    print("Evaluating model accuracy...")
    predictions = model.transform(testData)
    
    evaluator = BinaryClassificationEvaluator(labelCol="label")
    accuracy = evaluator.evaluate(predictions)
    print(f"Model Accuracy (AUC): {accuracy * 100:.2f}%") # Should be > 80%

    # --- 5. Save the Model ---
    # We are now saving to the 'models/' folder
    model_path = "models/spark_sentiment_model_v1"
    print(f"Saving model to: {model_path}")
    
    # Use .overwrite() to avoid errors if you run this multiple times
    model.write().overwrite().save(model_path)
    print("Model saved successfully!")

    # --- 6. Stop Spark ---
    spark.stop()
    print("Application finished.")

if __name__ == "__main__":
    main()