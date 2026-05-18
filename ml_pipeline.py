from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import CountVectorizer, IDF, RegexTokenizer, StopWordsRemover


def main():
    spark = SparkSession.builder 
        .appName("ml_pipeline") 
        .master("local[*]") 
        .getOrCreate()

    gold_path = "gold"
    model_path = "spark_sentiment_model"

    df = spark.read.parquet(gold_path)

    train, test = df.randomSplit([0.8, 0.2], seed=42)

    tokenizer = RegexTokenizer(inputCol="text_clean", outputCol="tokens", pattern="\\W")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")
    vectorizer = CountVectorizer(inputCol="filtered", outputCol="raw_features", vocabSize=10000, minDF=5)
    idf = IDF(inputCol="raw_features", outputCol="features")
    lr = LogisticRegression(featuresCol="features", labelCol="sentiment_label", maxIter=20)

    pipeline = Pipeline(stages=[tokenizer, remover, vectorizer, idf, lr])
    model = pipeline.fit(train)

    predictions = model.transform(test)
    evaluator = BinaryClassificationEvaluator(labelCol="sentiment_label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    auc = evaluator.evaluate(predictions)

    print(f"Test AUC: {auc:.4f}")
    model.write().overwrite().save(model_path)
    print(f"Model saved to: {model_path}")

    spark.stop()


if __name__ == "__main__":
    main()
