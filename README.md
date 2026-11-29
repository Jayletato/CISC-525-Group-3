# Energy Demand Prediction & Optimization

**CISC 525 – Big Data Architectures · Final Project · Group 3**
Justin Joseph, Sisi Zhang, Keito Kono

A batch big-data pipeline that predicts next-day hourly electricity demand for the PJM grid (13 U.S. states and Washington, D.C.). It processes 11 years of hourly demand and weather data with Apache Spark, trains machine learning models with Spark MLlib, and presents the predictions in a Power BI dashboard for executives and resource planners.

**Final model:** Random Forest, 15 features, **3.3% average error (MAPE)** on 2024–2026 data it never saw during training.

---

## Repository structure

```
data/        pjm_demand_weather_hourly_v1.parquet   raw source data
scripts/     job1_prepare_features.py               Spark job 1: cleaning and feature engineering
             job2_train_predict.py                  Spark job 2: train, evaluate and predict (MLlib)
output/      pjm_predictions.csv                    hourly predictions, Jan 2024 to Oct 2026
dashboard/   Dashboard.pbix                         Power BI dashboard (3 pages)
README.md
```

---

## Data

| | |
|---|---|
| **Dataset** | PJM Hourly Demand + Population-Weighted Weather ([Hugging Face: Arimancy/pjm-demand-weather](https://huggingface.co/datasets/Arimancy/pjm-demand-weather)) |
| **File** | `pjm_demand_weather_hourly_v1.parquet` (about 10 MB) |
| **Coverage** | July 1, 2015 to October 25, 2026, hourly, with no missing hours |
| **Size** | 99,232 rows × 44 columns |
| **Demand source** | U.S. Energy Information Administration, Form EIA-930 (cleaned by the PUDL project) |
| **Weather source** | Open-Meteo (ERA5 reanalysis) for 10 cities across the PJM region |

Key columns:

| Column | Description |
|---|---|
| `demand_mwh` | Total hourly electricity demand across the PJM grid (the prediction target) |
| `datetime_utc`, `datetime_local` | Timestamp in UTC and in Eastern time |
| `hour`, `day_of_week`, `month`, `is_weekend`, `is_holiday_observed` | Calendar information |
| `temp_pop_wt_f`, `apparent_temp_pop_wt_c`, `hdh_65`, `cdh_65`, … | Population-weighted weather and heating/cooling degree hours |
| `demand_is_imputed`, `weather_is_preliminary`, `temp_is_missing` | Data-quality flags |

---

## Architecture

```
Raw Parquet ──► Cloud storage (raw/)
                     │
                     ▼
         Spark Job 1: clean + create features
                     │
                     ▼
            Cloud storage (processed/features/, one folder per year)
                     │
                     ▼
         Spark Job 2: MLlib train, test, predict
                     │
                     ▼
            Cloud storage (output/: model + predictions)
                     │
                     ▼
         CSV export ──► Power BI dashboard
```

- **Compute:** Apache Spark on a Google Cloud Dataproc cluster.
- **Storage:** Google Cloud Storage (`gs://`). The scripts also work with Amazon S3 (`s3a://`); see [Using Amazon S3 instead](#using-amazon-s3-instead).
- **Future extension (not built):** real-time processing with Apache Kafka and Spark Structured Streaming.

### Job 1: Data processing & feature engineering (`job1_prepare_features.py`)
1. Reads the raw Parquet file.
2. Drops hours whose weather data is not final yet (`weather_is_preliminary`, `temp_is_missing`).
3. Creates demand-history ("lag") features. All of them use demand that is at least 24 hours old, so the model makes a true day-ahead forecast:
   - `lag_24`: demand at the same hour yesterday
   - `lag_168`: demand at the same hour last week
   - `roll_mean_24`: average demand over the 24 hours ending one day earlier
4. Writes the feature table as Parquet, partitioned by year.

### Job 2: Machine learning (`job2_train_predict.py`)
1. Reads the feature table.
2. Splits the data by time: **train** July 2015 to December 2023, **test** January 2024 to October 2026.
3. Trains the selected model and prints RMSE, MAE, MAPE and feature importance.
4. Saves the trained model, the predictions as Parquet, and one CSV file for Power BI.

Experiment settings (`MODEL`, `FEATURES`, `TEST_START`) are at the top of Job 2.

---

## How to run

### Option A: Google Cloud Dataproc (what we used)

Requirements: a Dataproc cluster (Spark 3.5), the `gcloud` CLI, and a Cloud Storage bucket.

```bash
# 1. Set these once
BUCKET=gs://YOUR-BUCKET
CLUSTER=YOUR-CLUSTER
REGION=us-east4
gcloud config set project YOUR-PROJECT-ID

# 2. Upload the data and scripts
gcloud storage cp data/pjm_demand_weather_hourly_v1.parquet $BUCKET/pjm/raw/
gcloud storage cp scripts/job1_prepare_features.py scripts/job2_train_predict.py $BUCKET/

# 3. Job 1: cleaning and feature engineering
gcloud dataproc jobs submit pyspark $BUCKET/job1_prepare_features.py \
    --cluster=$CLUSTER --region=$REGION \
    -- "$BUCKET/pjm/raw/pjm_demand_weather_hourly_v1.parquet" "$BUCKET/pjm/processed/features/"

# 4. Job 2: train, evaluate and predict
gcloud dataproc jobs submit pyspark $BUCKET/job2_train_predict.py \
    --cluster=$CLUSTER --region=$REGION \
    -- "$BUCKET/pjm/processed/features/" "$BUCKET/pjm/output/"

# 5. Download the predictions for Power BI
gcloud storage cp "$BUCKET/pjm/output/predictions_random_forest_csv/part-*.csv" output/pjm_predictions.csv
```

Add `--async` to a submit command to get the terminal back immediately. The job output (row counts, error metrics, feature importance) is also saved under **Dataproc → Jobs → Output** in the Google Cloud console.

### Option B: Local machine (no cloud needed)

Requirements: Python 3.9+ and Java 17.

```bash
pip install pyspark
spark-submit --master "local[*]" scripts/job1_prepare_features.py \
    data/pjm_demand_weather_hourly_v1.parquet work/features
spark-submit --master "local[*]" scripts/job2_train_predict.py \
    work/features work/output
```

### Using Amazon S3 instead
Use `s3a://YOUR-BUCKET/...` paths, and give the cluster the S3 connector and credentials. You can pass them per job:
```bash
--jars="$BUCKET/jars/hadoop-aws-3.3.6.jar,$BUCKET/jars/aws-java-sdk-bundle-1.12.367.jar" \
--properties="spark.hadoop.fs.s3a.access.key=<ACCESS_KEY>,spark.hadoop.fs.s3a.secret.key=<SECRET_KEY>,spark.hadoop.fs.s3a.impl=org.apache.hadoop.fs.s3a.S3AFileSystem"
```
Or you can add the same four settings once to `/etc/spark/conf/spark-defaults.conf` on the cluster's master node. The AWS user needs `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject`, `s3:ListBucket`, `s3:AbortMultipartUpload` and `s3:ListBucketMultipartUploads` on the bucket. Never commit access keys to the repository.

### Expected output
- Job 1 prints: 99,232 raw rows → 99,091 after cleaning → 98,923 with features.
- Job 2 (Random Forest, all 15 features) prints a MAPE of about **3.29%**.
- Results are reproducible: the tree models use a fixed seed (`seed=42`).

Both scripts set Spark's time zone to `America/New_York`, so the timestamps in the CSV are in Eastern time, PJM's local time, whatever time zone the cluster runs in.

---

## Experiments & results

Every run was trained on July 2015 to December 2023 and tested on January 2024 to October 2026. Lower error is better.

**A. Which model? (all 15 features)**

| Model | MAPE | MAE (MW) | RMSE (MW) |
|---|---|---|---|
| Linear Regression | 3.99% | 3,842 | 4,817 |
| Gradient-Boosted Trees | 3.34% | 3,285 | 4,203 |
| **Random Forest** | **3.28%** | **3,255** | **4,191** |

**B. Which data? (Random Forest)**

| Features | Count | MAPE | MAE (MW) | RMSE (MW) |
|---|---|---|---|---|
| Calendar only | 5 | 7.90% | 8,210 | 11,407 |
| + Demand history (lags) | 8 | 4.17% | 4,188 | 5,751 |
| + Weather | 15 | **3.28%** | **3,255** | **4,191** |

The experiment runs used a train/test cutoff of midnight UTC. The final pipeline run, with the cutoff at midnight Eastern time, scored 3.29%. Moving 5 hours of data across the cutoff doesn't change any conclusion.

**Key findings**
- Random Forest is the most accurate model, narrowly ahead of Gradient-Boosted Trees. Both tree models clearly beat linear regression.
- Combining data sources cuts the error by 58% compared with calendar information alone.
- The most important inputs are demand at the same hour yesterday, then heat-related weather (cooling degree hours, temperature).

---

## Dashboard (`dashboard/Dashboard.pbix`)

Built in Power BI from `pjm_predictions.csv`:

1. **Forecast vs. Actual:** actual and predicted demand over time, with a date slicer and summary cards.
2. **What Drives Demand:** the daily cycle, the monthly cycle, and demand by temperature.
3. **Maintenance Planner:** a heat map of average predicted demand by month and hour. The lowest-demand cells (early morning in May and October) are the recommended maintenance windows.

Columns in `pjm_predictions.csv`: `datetime_local`, `demand_mwh`, `predicted_mwh`, `error_mwh`, `abs_error_mwh`, `pct_error`, `hour`, `month`, `day_of_week`, `month_name`, `day_name`, `temp_f`.

---

## Limitations

- **Extreme peaks are under-predicted.** Error rises to about 5.5% in the top 1% of demand hours (for example, the July 2026 heat wave), because tree models cannot predict beyond the highest demand they saw in training.
- **Weather is observed, not forecast.** In daily use, the model would rely on weather forecasts, which add their own error.
- **Batch only.** Predictions are produced when the jobs are run; real-time streaming is a planned extension.

---

## References

- Arimancy LLC. (2026). *PJM hourly demand + population-weighted weather* [Data set]. Hugging Face. https://huggingface.co/datasets/Arimancy/pjm-demand-weather
- U.S. Energy Information Administration. *Hourly Electric Grid Monitor (Form EIA-930).* https://www.eia.gov/electricity/gridmonitor/
- Open-Meteo. *Historical Weather API (ERA5).* https://open-meteo.com/en/docs/historical-weather-api
- Roy, B. (2026, August 20). University of Houston report predicts U.S. electricity demand could rise 32% by 2030. *University of Houston Newsroom.* https://www.uh.edu/news-events/stories/2026/august/08202026-electricity-demand-increase.php
