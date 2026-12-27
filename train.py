from pathlib import Path
import json
import torch
from datasets import load_dataset
from transformers import Trainer, TrainingArguments, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from common import get_tokenizer, load_base

MAX_LENGTH = 768
SEED = 42

def main():
    set_seed(SEED)
    tokenizer = get_tokenizer()
    raw = load_dataset("json", data_files={
        "train": "data/train.jsonl",
        "validation": "data/validation.jsonl",
    })

    def encode(example):
        messages = example["messages"]
        # End at the assistant header, before its answer.
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False)

        if full[:len(prefix)] != prefix:
            raise ValueError(f"Chat-template prefix mismatch: {example['id']}")
        if len(full) > MAX_LENGTH:
            raise ValueError(f"Example {example['id']} exceeds {MAX_LENGTH} tokens")
        if len(full) <= len(prefix):
            raise ValueError(f"No answer tokens: {example['id']}")

        return {
            "input_ids": full,
            "attention_mask": [1] * len(full),
            "labels": [-100] * len(prefix) + full[len(prefix):],
        }

    encoded = raw.map(encode, remove_columns=raw["train"].column_names)

    def collate(features):
        # Pad inputs and masks to a batch length; ignore padded labels in loss.
        width = max(len(x["input_ids"]) for x in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for x in features:
            pad = width - len(x["input_ids"])
            batch["input_ids"].append(x["input_ids"] + [tokenizer.pad_token_id] * pad)
            batch["attention_mask"].append(x["attention_mask"] + [0] * pad)
            batch["labels"].append(x["labels"] + [-100] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

    sample = encoded["train"][0]
    targets = [t for t in sample["labels"] if t != -100]
    print("First training target:", tokenizer.decode(targets))
    assert len(targets) > 0
    assert len(sample["input_ids"]) == len(sample["labels"])

    model = load_base()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    bf16 = torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir="artifacts/checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        gradient_checkpointing=True,
        fp16=not bf16,
        bf16=bf16,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=collate,
        processing_class=tokenizer,
    )
    trainer.train()

    out = Path("artifacts/adapter")
    model.config.use_cache = True
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    Path("results").mkdir(exist_ok=True)
    with open("results/training_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print("Saved adapter:", out)

if __name__ == "__main__":
    main()
