# This script is the final version.
# It loads our model and writes the stream output to ELASTICSEARCH
# so we can see it in our KIBANA dashboard.

import time
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, regexp_replace
import pyspark.sql.functions as F
from pyspark.sql.types import StringType, StructType, StructField

def main():
    print("Starting Spark session for streaming to Elastic...")
    
    # This .config() line is the magic.
    # We are now using the Scala 2.13 version of the connector
    # to match your modern PySpark installation.
    spark = SparkSession.builder \
        .appName("SentimentStreamToElastic") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.jars.packages", "org.elasticsearch:elasticsearch-spark-30_2.12:7.17.0") \
        .config("spark.sql.parquet.compression.codec", "uncompressed") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    # --- 1. Load the Saved Model ---
    model_path = "models/spark_sentiment_model_v1"
    print(f"Loading our trained model from {model_path}...")
    model = PipelineModel.load(model_path)
    print("Model loaded successfully.")

    # --- 2. Set up the "Stream Source" ---
    data_path = "data/"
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
        .load(data_path)

    # --- 3. Clean the Streaming Text ---
    # Same cleaning steps as our training script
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

    # Convert prediction (0.0 or 1.0) to a readable string
    def to_sentiment(prediction):
        return "Positive" if prediction == 1.0 else "Negative"
    
    sentiment_udf = F.udf(to_sentiment, StringType())

    output_df = predictions.select(
        "original_text",
        sentiment_udf(col("prediction")).alias("sentiment")
    )

    # --- 5. Define the Output (The "Sink") ---
    # This is the NEW part!
    # We write to format "org.elasticsearch.spark.sql"
    
    print("Starting stream... writing to Elasticsearch.")
    print("Go to http://localhost:5601 to build your dashboard!")
    time.sleep(2) # Give you time to read this message
    
    query = output_df.writeStream \
        .format("org.elasticsearch.spark.sql") \
        .outputMode("append") \
        .option("es.resource", "sentiment_stream/tweet") \
        .option("es.nodes", "localhost") \
        .option("es.port", "9200") \
        .option("es.nodes.wan.only", "true") \
        .option("checkpointLocation", "results/elastic_checkpoint") \
        .start()

    query.awaitTermination()

if __name__ == "__main__":
    main()
