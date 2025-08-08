import random

from peft import prepare_model_for_kbit_training
from transformers import DataCollatorForLanguageModeling


def main():
    import os
    import pandas as pd
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        BitsAndBytesConfig,
        EvalPrediction,
    )
    from peft import get_peft_model, LoraConfig, TaskType
    import torch
    import numpy as np
    # ─── 1) CONFIG ────────────────────────────────────────────────────────────────
    MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
    CSV_PATH = "Student_performance_data_with_desired.csv"  # must have cols: StudyTimeWeekly, Absences, Tutoring, GPA
    OUTPUT_DIR = "./study_model"
    LR = 5e-5
    MICRO_BS = 1
    EVAL_BS = 1
    EPOCHS = 8
    WEIGHT_DECAY = 0.01
    TEST_SIZE = 0.1
    MAX_LEN = 12

    # LoRA hyperparams
    LORA_R = 8
    LORA_ALPHA = 16
    LORA_DROPOUT = 0.05

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    # ─── 2) LOAD & SPLIT DATA ────────────────────────────────────────────────────
    df = pd.read_csv(CSV_PATH)

    def make_pair(r):
        prompt = (
            "You are an academic advisor. "
            f"Current GPA: {r.GPA:.2f}. "
            f"Absences: {int(r.Absences)}. "
            f"Tutoring? {bool(r.Tutoring)}. "
            f"Desired GPA: {r.DesiredGPA:.2f}.\n\n"
            "How many hours per week should they study?"
        )
        target = f"{r.RequiredHours:.2f}"
        return {"input_text": prompt, "target_text": target}

    raw_ds = Dataset.from_list([make_pair(r) for _, r in df.iterrows()])
    dataset = raw_ds.train_test_split(test_size=TEST_SIZE)  # keys: "train" & "test"

    # ─── 3) TOKENIZER + MODEL + LoRA (FP16) ───────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
    )

    model = get_peft_model(model, lora_cfg)
    #model.gradient_checkpointing_disable()
    model.config.use_cache = False

    # ─── 4) TOKENIZATION ──────────────────────────────────────────────────────────
    def tokenize_fn(batch):
        in_tok = tokenizer(
            batch["input_text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )
        tgt_tok = tokenizer(
            batch["target_text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )
        in_tok["labels"] = tgt_tok["input_ids"]
        return in_tok

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["input_text", "target_text"],
    )

    # ─── 5) TRAINER SETUP ─────────────────────────────────────────────────────────
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=LR,
        per_device_train_batch_size=MICRO_BS,
        per_device_eval_batch_size=EVAL_BS,
        gradient_accumulation_steps=16,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        push_to_hub=True,
        dataloader_pin_memory=True,
        label_names=["labels"],
        eval_accumulation_steps=8,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    # ─── 6) TRAIN ────────────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    #uncomment for first train
    #trainer.train()
    #uncomment for resume
    trainer.train(resume_from_checkpoint=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("✅ Fine-tuning complete. Model + LoRA adapters saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
