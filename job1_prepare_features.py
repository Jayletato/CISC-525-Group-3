"""
JOB 1 - Data Processing & Feature Engineering
---------------------------------------------
Reads the raw PJM file from S3, cleans it, adds "memory" features
(what demand looked like yesterday / last week), and writes a clean
feature table back to S3 for Job 2 to use.

Usage (example):
  spark-submit job1_prepare_features.py \
      s3a://YOUR-BUCKET/raw/pjm_demand_weather_hourly_v1.parquet \
      s3a://YOUR-BUCKET/processed/features/
"""
import sys
from pyspark.sql import SparkSession, functions as F, Window

input_path = sys.argv[1]    # raw parquet file in S3
output_path = sys.argv[2]   # folder in S3 for the clean feature table

spark = SparkSession.builder.appName("pjm-job1-prepare-features")\
    .config("spark.sql.session.timeZone", "America/New_York").getOrCreate()  # show times in PJM's local (Eastern) time

# ---------------------------------------------------------------
# 1. LOAD the raw data
# ---------------------------------------------------------------
raw = spark.read.parquet(input_path)
print("Raw rows:", raw.count())

# ---------------------------------------------------------------
# 2. CLEAN
#    - Drop the last few days where weather is not final yet.
#    - (Optional experiment) also drop rows where demand was imputed.
# ---------------------------------------------------------------
clean = raw.filter((F.col("weather_is_preliminary") == False) &
                   (F.col("temp_is_missing") == False))
# clean = clean.filter(F.col("demand_is_imputed") == False)   # <- try this later
print("Rows after cleaning:", clean.count())

# Keep only the columns we need (target + candidate features)
clean = clean.select(
    "datetime_utc", "datetime_local",
    "demand_mwh",                                   # what we predict
    "hour", "day_of_week", "month",                 # calendar
    F.col("is_weekend").cast("int").alias("is_weekend"),
    F.col("is_holiday_observed").cast("int").alias("is_holiday"),
    "temp_pop_wt_f", "apparent_temp_pop_wt_c",      # weather
    "hdh_65", "cdh_65",
    "cloud_cover_pop_wt_pct", "shortwave_radiation_pop_wt_wm2", "snowfall_pop_wt_cm",
)

# ---------------------------------------------------------------
# 3. FEATURE ENGINEERING - "lag" features
#    We want to predict demand one day ahead, so we only use demand
#    values that are at least 24 hours old.
#    Note: a window ordered over the whole table sends all rows to one
#    worker. Fine for ~100k rows; at much larger scale you would
#    partition the window (e.g. by region).
# ---------------------------------------------------------------
w = Window.orderBy("datetime_utc")
features = (clean
    .withColumn("lag_24", F.lag("demand_mwh", 24).over(w))     # same hour yesterday
    .withColumn("lag_168", F.lag("demand_mwh", 168).over(w))   # same hour last week
    .withColumn("roll_mean_24",                                 # avg of the 24 hours ending 24h ago
                F.avg("demand_mwh").over(w.rowsBetween(-47, -24)))
    .dropna(subset=["lag_168", "roll_mean_24"])                 # first week has no history
    .withColumn("year", F.year("datetime_local")))

print("Rows in feature table:", features.count())
features.show(5, truncate=False)

# ---------------------------------------------------------------
# 4. SAVE the feature table back to S3 (Parquet, one folder per year)
# ---------------------------------------------------------------
features.write.mode("overwrite").partitionBy("year").parquet(output_path)
print("Saved features to", output_path)
spark.stop()
