# This is the "Data Analyst" script.
# It uses Spark SQL to analyze the results we just saved.

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def main():
    print("Starting Spark SQL session...")
    spark = SparkSession.builder \
        .appName("AnalyzeResults") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    # --- 1. Load Our Saved Results ---
    # We point to the 'tweets' folder. Spark is smart enough to
    # read all the JSON files inside, including the subfolders.
    results_path = "results/tweets/"
    print(f"Loading our analyzed data from {results_path}...")
    
    df = spark.read \
        .format("json") \
        .load(results_path)

    # --- 2. Create a "SQL View" ---
    # This creates a temporary "table" in Spark's memory
    # that we can run SQL queries against.
    df.createOrReplaceTempView("tweets")
    
    print("Data loaded. You can now run SQL queries.")
    
    # --- 3. Run Our First SQL Query ---
    # Let's get a simple count of positive vs. negative tweets
    
    print("Query 1: Total Positive vs. Negative Count")
    
    count_query = """
        SELECT 
            CASE 
                WHEN prediction = 1.0 THEN 'Positive'
                ELSE 'Negative'
            END AS sentiment,
            COUNT(*) AS total_count
        FROM tweets
        GROUP BY prediction
    """
    
    count_result = spark.sql(count_query)
    count_result.show()

    # --- 4. Run a More Advanced Query ---
    # Let's find the most common words in NEGATIVE tweets
    
    print("Query 2: Most Common Words in Negative Tweets")
    
    # We can use all the same Spark functions as before!
    from pyspark.ml.feature import Tokenizer, StopWordsRemover
    
    # Get just the negative tweets
    negative_tweets_df = df.filter(col("prediction") == 0.0)
    
    # Tokenize (split into words)
    tokenizer = Tokenizer(inputCol="original_text", outputCol="words")
    words_df = tokenizer.transform(negative_tweets_df)
    
    # Remove stop words (like 'a', 'the', 'is')
    remover = StopWordsRemover(inputCol="words", outputCol="filteredWords")
    filtered_words_df = remover.transform(words_df)
    
    # Explode the array of words into one word per row
    from pyspark.sql.functions import explode
    words_per_row_df = filtered_words_df.select(
        explode(col("filteredWords")).alias("word")
    )
    
    # Now, just do a SQL-style group and count
    word_count_df = words_per_row_df.groupBy("word").count()
    
    # Get the top 20 most common negative words
    from pyspark.sql.functions import desc
    top_negative_words = word_count_df.orderBy(desc("count")).limit(20)
    
    top_negative_words.show()

    # --- 5. Stop Spark ---
    spark.stop()
    print("Analysis finished.")

if __name__ == "__main__":
    main()