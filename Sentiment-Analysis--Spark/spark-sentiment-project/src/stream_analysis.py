# This script is Component 3: The Real-Time Analysis
#
# It will:
# 1. Load our saved model from the /models folder
# 2. "Simulate" a live stream by reading our CSV file
# 3. Apply the model to the stream and print results to the console

import time
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, regexp_replace
import pyspark.sql.functions as F

def main():
    print("Starting Spark session for streaming...")
    spark = SparkSession.builder \
        .appName("SentimentStreamAnalysis") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    # --- 1. Load the Saved Model ---
    model_path = "models/spark_sentiment_model_v1"
    print(f"Loading our trained model from {model_path}...")
    
    try:
        model = PipelineModel.load(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print("="*50)
        print(f"Error loading model: {e}")
        print("Please make sure you have run 'train_model.py' successfully.")
        print("="*50)
        spark.stop()
        return

    # --- 2. Set up the "Stream Source" ---
    # We will "simulate" a stream by reading our CSV file.
    # Spark can read a file as a stream, processing one line at a time.
    
    data_path = "data/" # We point to the *folder*
    
    # We need to tell Spark what the data "schema" (column structure) looks like.
    # We only care about the 'text' column (column 5)
    from pyspark.sql.types import StructType, StructField, StringType
    
    # Define the schema for the CSV
    # Col 0 is label, Col 5 is text. We'll grab both.
    schema = StructType([
        StructField("label_raw", StringType(), True),
        StructField("id", StringType(), True),
        StructField("date", StringType(), True),
        StructField("query", StringType(), True),
        StructField("user", StringType(), True),
        StructField("text", StringType(), True) # This is the one we want
    ])

    print(f"Setting up a 'simulated' stream from {data_path}...")
    
    # readStream: Creates a streaming DataFrame
    # schema: We provide the schema we just defined
    # option("maxFilesPerTrigger", 1): Process one file (or part of file) at a time.
    stream_df = spark.readStream \
        .schema(schema) \
        .format("csv") \
        .option("maxFilesPerTrigger", 1) \
        .load(data_path)

    # --- 3. Clean the Streaming Text ---
    # We must apply the *exact same* cleaning steps as we did in training.
    
    clean_stream = stream_df.withColumn("text_cleaned", 
        regexp_replace("text", r"http\S+", "")       # Remove URLs
    ).withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"@\w+", "")   # Remove user mentions
    ).withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"[\p{Punct}]", "") # Remove punctuation
    ).withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"\d+", "")    # Remove numbers
    ).withColumn("text_cleaned",
        F.lower(col("text_cleaned"))                     # Convert to lowercase
    )
    
    # We need to alias the "text_cleaned" column to "text"
    # because that is what our saved pipeline *expects* as input.
    final_stream = clean_stream.select(
        col("text").alias("original_text"),
        col("text_cleaned").alias("text") # Rename for the pipeline
    )

    # --- 4. Apply the Model to the Stream ---
    print("Applying model to the live stream...")
    
    # This is the magic. We just "transform" the stream.
    # Spark handles all the complexity.
    predictions = model.transform(final_stream)

    # --- 5. Define the Output (The "Sink") ---
    
    # Let's make the output human-readable
    # We define a User Defined Function (UDF)
    def to_sentiment(prediction):
        return "Positive" if prediction == 1.0 else "Negative"

    sentiment_udf = F.udf(to_sentiment, StringType())

    output_df = predictions.select(
        "original_text",
        sentiment_udf(col("prediction")).alias("sentiment")
    )

    # writeStream: We're going to write the output
    # format("console"): Print it to the terminal
    # truncate=True: Snip long tweets to fit
    # outputMode("append"): Show only new rows
    
    print("Starting stream... (Use Ctrl+C to stop)")
    time.sleep(2) # Give you time to read
    
    query = output_df.writeStream \
        .format("console") \
        .outputMode("append") \
        .option("truncate", True) \
        .start()

    # awaitTermination: Keep the script running
    query.awaitTermination()

if __name__ == "__main__":
    main()
