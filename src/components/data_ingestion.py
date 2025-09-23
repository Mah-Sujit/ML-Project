# src/components/data_ingestion.py
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging
from src.components.data_transformation import (
    DataTransformation,
    DataTransformationConfig,
)
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig

# Project root: .../ML Project
PROJECT_ROOT = Path(__file__).resolve().parents[2]

@dataclass
class DataIngestionConfig:
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    train_data_path: Path = artifacts_dir / "train.csv"
    test_data_path: Path = artifacts_dir / "test.csv"
    raw_data_path: Path = artifacts_dir / "data.csv"

class DataIngestion:
    def __init__(self) -> None:
        self.ingestion_config = DataIngestionConfig()

    def _resolve_csv_path(self) -> Path:
        """Resolve dataset CSV path based on your repo layout."""
        # 1) Allow manual override
        env_csv = os.environ.get("DATA_CSV")
        if env_csv:
            p = Path(env_csv).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"DATA_CSV points to missing file: {p}")
            return p

        # 2) Your current layout: notebook/stud.csv
        default = PROJECT_ROOT / "notebook" / "stud.csv"
        if default.exists():
            return default

        # 3) Also accept old layout: notebook/data/stud.csv
        alt = PROJECT_ROOT / "notebook" / "data" / "stud.csv"
        if alt.exists():
            return alt

        # 4) Otherwise, pick the first CSV found in notebook/ or notebook/data/
        for d in (PROJECT_ROOT / "notebook", PROJECT_ROOT / "notebook" / "data"):
            csvs = sorted(d.glob("*.csv"))
            if csvs:
                logging.warning(f"'stud.csv' not found; using '{csvs[0].name}' from {d}.")
                return csvs[0]

        # 5) Nothing found
        raise FileNotFoundError(
            "No CSV found.\n"
            f"Tried: {default}\n"
            f"Also tried: {alt}\n"
            f"And any *.csv in: {PROJECT_ROOT/'notebook'} and {PROJECT_ROOT/'notebook'/'data'}"
        )

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method/component")
        try:
            csv_path = self._resolve_csv_path()
            logging.info(f"Reading dataset from: {csv_path}")
            df = pd.read_csv(csv_path)

            # Ensure artifacts directory exists
            self.ingestion_config.artifacts_dir.mkdir(parents=True, exist_ok=True)

            # Save raw copy
            df.to_csv(self.ingestion_config.raw_data_path, index=False)
            logging.info(f"Raw data saved to: {self.ingestion_config.raw_data_path}")

            # Train/test split
            logging.info("Train/test split initiated")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            # Save splits
            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)
            logging.info("Ingestion of the data is completed")

            return (
                str(self.ingestion_config.train_data_path),
                str(self.ingestion_config.test_data_path),
            )

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr, test_arr, _ = data_transformation.initiate_data_transformation(
        train_data, test_data
    )

    model_trainer = ModelTrainer()
    print(model_trainer.initiate_model_trainer(train_arr, test_arr))
