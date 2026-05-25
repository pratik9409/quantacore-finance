"""QuantaCore FinSage — DPO Training Pipeline.

Complete DPO training pipeline using TRL DPOTrainer with LoRA, 4-bit
quantization, and W&B experiment tracking.
"""

from __future__ import annotations

__all__ = ["FinSageDPOTrainer"]

from typing import TYPE_CHECKING, Any

from loguru import logger

from src.config import Settings, get_settings

if TYPE_CHECKING:
    from datasets import Dataset


class FinSageDPOTrainer:
    """DPO fine-tuning pipeline for the FinSage financial LLM.

    Args:
        settings: Application settings.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model: Any = None
        self._tokenizer: Any = None

    def load_base_model(
        self,
        quantize_4bit: bool = True,
    ) -> tuple[Any, Any]:
        """Load Mistral-7B with optional 4-bit quantization and LoRA.

        Args:
            quantize_4bit: Whether to apply 4-bit quantization.

        Returns:
            Tuple of (model, tokenizer).
        """
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_id = self._settings.hf_finsage_model
        logger.info("Loading base model: {m} (4bit={q})", m=model_id, q=quantize_4bit)

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=self._settings.hf_token,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model_kwargs: dict[str, Any] = {
            "token": self._settings.hf_token,
            "trust_remote_code": True,
            "device_map": "auto",
        }

        if quantize_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = bnb_config

        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

        if quantize_4bit:
            model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        trainable, total = model.get_nb_trainable_parameters()
        logger.info(
            "LoRA applied: {t}/{a} trainable params ({p:.2f}%)",
            t=trainable,
            a=total,
            p=100 * trainable / total,
        )

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def train(self, dataset: Dataset, run_name: str = "finsage-dpo") -> str:
        """Run DPO training and return checkpoint path.

        Args:
            dataset: HuggingFace Dataset with prompt, chosen, rejected columns.
            run_name: W&B run name.

        Returns:
            Path to the best checkpoint directory.
        """
        import wandb
        from trl import DPOConfig, DPOTrainer

        if self._model is None or self._tokenizer is None:
            self.load_base_model()

        checkpoint_dir = self._settings.checkpoints_dir / "finsage" / run_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if self._settings.wandb_api_key:
            wandb.init(
                project=self._settings.wandb_project,
                entity=self._settings.wandb_entity or None,
                name=run_name,
                config={
                    "model": self._settings.hf_finsage_model,
                    "beta": 0.1,
                    "lr": 5e-7,
                    "epochs": 3,
                    "lora_r": 16,
                    "lora_alpha": 32,
                },
            )

        logger.info("Starting DPO training: {name}", name=run_name)

        split = dataset.train_test_split(test_size=0.1, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]

        training_args = DPOConfig(
            beta=0.1,
            max_length=1024,
            max_prompt_length=512,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=5e-7,
            num_train_epochs=3,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            logging_steps=10,
            eval_steps=50,
            save_steps=100,
            output_dir=str(checkpoint_dir),
            report_to="wandb" if self._settings.wandb_api_key else "none",
            fp16=True,
            remove_unused_columns=False,
            save_total_limit=3,
            load_best_model_at_end=True,
            evaluation_strategy="steps",
            logging_first_step=True,
            run_name=run_name,
        )

        trainer = DPOTrainer(
            model=self._model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self._tokenizer,
        )

        logger.info(
            "Training started with {n} train / {e} eval samples",
            n=len(train_dataset),
            e=len(eval_dataset),
        )
        trainer.train()

        best_path = str(checkpoint_dir / "best")
        trainer.save_model(best_path)
        self._tokenizer.save_pretrained(best_path)

        if self._settings.wandb_api_key:
            wandb.finish()

        logger.info("Training completed. Best checkpoint: {p}", p=best_path)
        return best_path
