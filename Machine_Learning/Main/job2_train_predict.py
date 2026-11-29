"""
JOB 2 - Spark MLlib: train, evaluate, predict
---------------------------------------------
Reads the feature table from Job 1, trains a model on older data,
tests it on newer data, and saves the model + predictions to S3.

Usage (example):
  spark-submit job2_train_predict.py \
      s3a://YOUR-BUCKET/processed/features/ \
      s3a://YOUR-BUCKET/output/
"""
import sys
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

features_path = sys.argv[1]   # output folder of Job 1
output_path = sys.argv[2].rstrip("/")   # where model + predictions go

# =================================================================
# EXPERIMENT SETTINGS - change these and re-run to compare results
# =================================================================
MODEL = "random_forest"        # "linear", "random_forest", or "gbt"
TEST_START = "2024-01-01"      # everything before = training, after = testing
FEATURES = [
    # calendar
    "hour", "day_of_week", "month", "is_weekend", "is_holiday",
    # demand history (lags)
    "lag_24", "lag_168", "roll_mean_24",
    # weather
    "temp_pop_wt_f", "apparent_temp_pop_wt_c", "hdh_65", "cdh_65",
    "cloud_cover_pop_wt_pct", "shortwave_radiation_pop_wt_wm2", "snowfall_pop_wt_cm",
]
# =================================================================

spark = SparkSession.builder.appName("pjm-job2-train-predict")\
    .config("spark.sql.session.timeZone", "America/New_York").getOrCreate()  # show times in PJM's local (Eastern) time
data = spark.read.parquet(features_path)

# 1. SPLIT BY TIME (never random for time series - the model must not see the future)
train = data.filter(F.col("datetime_utc") < TEST_START)
test = data.filter(F.col("datetime_utc") >= TEST_START)
print("Training rows:", train.count(), "| Test rows:", test.count())

# 2. BUILD THE MODEL
#    VectorAssembler packs the feature columns into one "features" vector,
#    which is the input format every MLlib model expects.
if MODEL == "linear":
    model = LinearRegression(labelCol="demand_mwh", regParam=0.01)
elif MODEL == "gbt":
    model = GBTRegressor(labelCol="demand_mwh", maxIter=80, maxDepth=6, seed=42)
else:
    model = RandomForestRegressor(labelCol="demand_mwh", numTrees=60, maxDepth=12, seed=42)

pipeline = Pipeline(stages=[
    VectorAssembler(inputCols=FEATURES, outputCol="features"),
    model,
])

# 3. TRAIN on the older data
fitted = pipeline.fit(train)

# 4. TEST on the newer data
pred = fitted.transform(test)

rmse = RegressionEvaluator(labelCol="demand_mwh", metricName="rmse").evaluate(pred)
mae = RegressionEvaluator(labelCol="demand_mwh", metricName="mae").evaluate(pred)
mape = pred.select(F.avg(F.abs(F.col("prediction") - F.col("demand_mwh"))
                         / F.col("demand_mwh")) * 100).first()[0]

print("=" * 50)
print(f"Model: {MODEL}   Features: {len(FEATURES)}")
print(f"RMSE: {rmse:,.0f} MW   MAE: {mae:,.0f} MW   MAPE: {mape:.2f}%")
print("=" * 50)

# Which inputs mattered most? (tree models only)
if MODEL in ("random_forest", "gbt"):
    importances = fitted.stages[-1].featureImportances.toArray()
    for name, score in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
        print(f"  {name:32s} {score:.3f}")

# 5. SAVE the trained model and the predictions to S3
fitted.write().overwrite().save(f"{output_path}/model_{MODEL}")

result = pred.select(
    "datetime_local", "demand_mwh",
    F.round("prediction", 0).alias("predicted_mwh"),
    F.round(F.col("prediction") - F.col("demand_mwh"), 0).alias("error_mwh"),
    # extra columns for the Power BI dashboard
    F.round(F.abs(F.col("prediction") - F.col("demand_mwh")), 0).alias("abs_error_mwh"),
    F.round(F.abs(F.col("prediction") - F.col("demand_mwh")) / F.col("demand_mwh") * 100, 2).alias("pct_error"),
    "hour", "month", "day_of_week",
    F.date_format("datetime_local", "MMM").alias("month_name"),
    F.date_format("datetime_local", "EEE").alias("day_name"),
    F.round("temp_pop_wt_f", 1).alias("temp_f"),
)
result.write.mode("overwrite").parquet(f"{output_path}/predictions_{MODEL}")
# one small CSV that is easy to open in Power BI or Excel
(result.withColumn("datetime_local", F.date_format("datetime_local", "yyyy-MM-dd HH:mm"))
       .coalesce(1).write.mode("overwrite").option("header", True)
       .csv(f"{output_path}/predictions_{MODEL}_csv"))

print("Saved model and predictions to", output_path)
spark.stop()
