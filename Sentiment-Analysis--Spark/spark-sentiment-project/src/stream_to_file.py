# This script is the final version.
# It loads our model and writes the stream output to files
# instead of the console.

import time
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, regexp_replace
from pyspark.sql.types import DoubleType
import pyspark.sql.functions as F

def main():
    print("Starting Spark session for streaming...")
    spark = SparkSession.builder \
        .appName("SentimentStreamToFile") \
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
        print(f"Error loading model: {e}")
        spark.stop()
        return

    # --- 2. Set up the "Stream Source" ---
    # Same as before, read from the /data folder
    data_path = "data/"
    from pyspark.sql.types import StructType, StructField, StringType
    schema = StructType([
        StructField("label_raw", StringType(), True),
        StructField("id", StringType(), True),
        StructField("date", StringType(), True),
        StructField("query", StringType(), True),
        StructField("user", StringType(), True),
        StructField("text", StringType(), True)
    ])

    print(f"Setting up a 'simulated' stream from {data_path}...")
    stream_df = spark.readStream \
        .schema(schema) \
        .format("csv") \
        .option("maxFilesPerTrigger", 5) \
        .load(data_path)  # Process bigger batches

    # --- 3. Clean the Streaming Text ---
    # Must be the exact same cleaning steps as training
    clean_stream = stream_df.withColumn("text_cleaned", 
        regexp_replace("text", r"http\S+", "")
    ).withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"@\w+", "")
    ).withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"[\p{Punct}]", "")
    ).withColumn("text_cleaned",
        regexp_replace("text_cleaned", r"\d+", "")
    ).withColumn("text_cleaned",
        F.lower(col("text_cleaned"))
    )
    
    final_stream = clean_stream.select(
        col("text").alias("original_text"),
        col("text_cleaned").alias("text")
    )

    # --- 4. Apply the Model to the Stream ---
    print("Applying model to the live stream...")
    predictions = model.transform(final_stream)

    # --- 5. Define the Output (The "Sink") ---
    # This is the NEW part!
    
    # We will write the original text, but add the prediction
    output_df = predictions.select(
        "original_text",
        col("prediction").cast(DoubleType()) # We'll use 0.0 and 1.0
    )

    # This is a file "sink". It writes the output to files.
    # format("json"): Let's save the output as JSON files.
    # path("results/"): Save them to a new folder named 'results'
    # partitionBy("prediction"): This is the magic! Spark will
    #    automatically create subfolders for 0.0 (Negative) and 1.0 (Positive).
    # checkpointLocation: Streaming requires a "checkpoint" to
    #    keep track of what it has processed.
    
    print("Starting stream... writing to /results folder. (Use Ctrl+C to stop)")
    time.sleep(2)
    
    query = output_df.writeStream \
        .format("json") \
        .outputMode("append") \
        .partitionBy("prediction") \
        .option("path", "results/tweets") \
        .option("checkpointLocation", "results/checkpoint") \
        .start()

    query.awaitTermination()

if __name__ == "__main__":
    main()
