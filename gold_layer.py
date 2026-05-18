from pyspark.sql import SparkSession
from pyspark.sql.functions import col, expr


def main():
    spark = SparkSession.builder 
        .appName("gold_layer") 
        .master("local[*]") 
        .getOrCreate()

    silver_path = "silver"
    gold_path = "gold"

    df = spark.read.parquet(silver_path)

    gold = df.select(
        col("sentiment_label"),
        col("text_clean"),
        col("tweet_id"),
        col("user"),
        col("date"),
    ).withColumn("text_length", expr("length(text_clean)")) 
        .withColumn("source", expr("'twitter'"))

    gold.write.mode("overwrite").parquet(gold_path)
    print(f"Gold layer written to: {gold_path}")

    spark.stop()


if __name__ == "__main__":
    main()
