from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, LongType, StringType


def main():
    spark = SparkSession.builder 
        .appName("bronze_layer") 
        .master("local[*]") 
        .getOrCreate()

    input_csv = "training.1600000.processed.noemoticon.csv"
    bronze_path = "bronze"

    schema = StructType([
        StructField("sentiment", IntegerType(), nullable=False),
        StructField("tweet_id", LongType(), nullable=False),
        StructField("date", StringType(), nullable=True),
        StructField("query", StringType(), nullable=True),
        StructField("user", StringType(), nullable=True),
        StructField("text", StringType(), nullable=True),
    ])

    df = spark.read 
        .option("header", "false") 
        .option("inferSchema", "false") 
        .option("quote", '"') 
        .option("escape", "\\") 
        .option("multiLine", "false") 
        .schema(schema) 
        .csv(input_csv)

    df.write.mode("overwrite").parquet(bronze_path)
    print(f"Bronze layer written to: {bronze_path}")

    spark.stop()


if __name__ == "__main__":
    main()
