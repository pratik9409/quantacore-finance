"""End-to-end DPO training script for FinSage."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from src.config import get_settings
from src.finsage.preference_generator import PreferenceDataGenerator
from src.finsage.trainer import FinSageDPOTrainer


async def main() -> None:
    """Run the complete DPO training pipeline."""
    settings = get_settings()
    logger.info("Starting FinSage DPO training pipeline")

    generator = PreferenceDataGenerator(settings)
    dataset = await generator.generate_pairs(n_pairs=500)
    logger.info("Generated {n} preference pairs", n=len(dataset))

    trainer = FinSageDPOTrainer(settings)
    checkpoint_path = trainer.train(dataset, run_name="finsage-dpo-v1")
    logger.info("Training complete. Checkpoint: {p}", p=checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
