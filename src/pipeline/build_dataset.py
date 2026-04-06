import pandas as pd
import os
import structlog

logger = structlog.get_logger()

RAW_DIR = "data/raw"
OUTPUT_FILE = "data/merged_data.csv"

def build_dataset():
    logger.info("Loading raw CSVs")
    try:
        activity_df = pd.read_csv(os.path.join(RAW_DIR, "dailyActivity_merged.csv"))
        sleep_df = pd.read_csv(os.path.join(RAW_DIR, "sleepDay_merged.csv"))
        hr_df = pd.read_csv(os.path.join(RAW_DIR, "heartrate_seconds_merged.csv"))

    except FileNotFoundError as e:
        logger.error("missing file", error=str(e))
        print("Error: Please ensure the CSVs are in the correct data/raw directory.")

    logger.info("Normalizing dates")
    activity_df['Date'] = pd.to_datetime(activity_df['ActivityDate'], format='mixed').dt.date
    sleep_df['Date'] = pd.to_datetime(sleep_df['SleepDay'], format='mixed').dt.date
    hr_df['Date'] = pd.to_datetime(hr_df['Time'], format='mixed').dt.date

    logger.info("aggregating_heart_rate")
    
    daily_hr_df = hr_df.groupby(['Id', 'Date'])['Value'].quantile(0.05).reset_index()
    daily_hr_df.rename(columns={'Value': 'RestingHeartRate'}, inplace=True)

    logger.info("merging_tables")
    
    merged_df = pd.merge(activity_df, sleep_df, on=['Id', 'Date'], how='inner')
    merged_df = pd.merge(merged_df, daily_hr_df, on=['Id', 'Date'], how='inner')

    final_df = merged_df[['Id', 'Date', 'RestingHeartRate', 'TotalMinutesAsleep', 'Calories']]
    final_df = final_df.dropna()
    final_df = final_df.sort_values(by=['Id', 'Date']).reset_index(drop=True)

    logger.info("saving_dataset", rows=len(final_df))
    final_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Success! Merged dataset saved to {OUTPUT_FILE} with {len(final_df)} rows.")

if __name__ == "__main__":
    build_dataset()