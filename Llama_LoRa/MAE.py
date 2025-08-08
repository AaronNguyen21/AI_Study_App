#!/usr/bin/env python3
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    GenerationConfig,
)
from peft import PeftModel
from sklearn.metrics import mean_absolute_error, mean_squared_error
import re
import math

# ─── 1) MODEL LOADER ──────────────────────────────────────────────────────────
def load_model(model_dir="study_model"):
    MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(
        base,
        model_dir,
        local_files_only=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    tokenizer.pad_token_id    = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer, device

# ─── 2) PROMPT + TARGET BUILDER (plain text) ────────────────────────────────
def make_pair(r):
    prompt = (
        "You are an academic advisor.\n"
        f"- Current GPA: {r.GPA:.2f}\n"
        f"- Absences: {int(r.Absences)}\n"
        f"- Tutoring: {bool(r.Tutoring)}\n"
        f"- Desired GPA: {r.DesiredGPA:.2f}\n\n"
        "QUESTION: How many hours per week should this student study?\n"
        "Please respond with a single decimal number (e.g. 12.34) and nothing else."
    )
    return {"input_text": prompt, "target_text": f"{r.RequiredHours:.2f}"}

# ─── 3) MAIN EVALUATION ──────────────────────────────────────────────────────
def main():
    model, tokenizer, device = load_model("study_model")

    # Load augmented CSV
    df = pd.read_csv("Student_performance_data_with_desired.csv")
    # 1) Inspect distribution
    print("RequiredHours stats:")
    print(df["RequiredHours"].describe(), "\n")

    df["RequiredHours_clipped"] = df["RequiredHours"].clip(lower=1.0)
    ds = Dataset.from_list([make_pair(r) for _, r in df.iterrows()])
    tokenized = ds.train_test_split(test_size=0.1)["test"]

    gen_config = GenerationConfig(
        max_new_tokens=6,
        do_sample=True,
        temperature=0.8,
        top_k=100,
        top_p=0.9,
        repetition_penalty=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    preds, labels = [], []
    for ex in tokenized:
        prompt_str = ex["input_text"]
        true_hours = float(ex["target_text"])

        inp = tokenizer(prompt_str, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                generation_config=gen_config
            )[0]

        prompt_len = inp["input_ids"].size(1)
        gen_ids = out_ids[prompt_len:].tolist()
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        m = re.search(r"[-+]?\d*\.\d+|\d+", gen_text)
        pred_hours = float(m.group()) if m else 0.0

        print("gen_text" +gen_text+ f" True: {true_hours:.2f}   Pred: {pred_hours:.2f}")

        labels.append(true_hours)
        preds.append(pred_hours)

    # Compute MAE and RMSE
    mae = mean_absolute_error(labels, preds)
    rmse = math.sqrt(mean_squared_error(labels, preds))

    print(f"Eval MAE: {mae:.3f} hours")
    print(f"Eval RMSE: {rmse:.3f} hours")

if __name__ == "__main__":
    main()

