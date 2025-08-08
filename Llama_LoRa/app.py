#!/usr/bin/env python3
from flask import Flask, request, jsonify, render_template_string, Blueprint
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig
from peft import PeftModel
from pathlib import Path
# ─── 1) MODEL & TOKENIZER SETUP ─────────────────────────────────────────────
def load_model(model_dir="study_model"):
    # Turn model_dir into a Path
    model_path = Path(model_dir)
    # If it's not absolute, interpret it relative to this file
    if not model_path.is_absolute():
        model_path = Path(__file__).parent / model_path
    # Resolve any symlinks / .. segments
    model_path = model_path.resolve()

    MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.eos_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return model, tokenizer, device

# Load once
model, tokenizer, device = load_model()

# ─── 2) Chat history (global, reset on each server start) ────────────────────
chat_history = []  # list of dicts: {'role': 'User'/'Assistant', 'text': ...}

# ─── 3) Generation helper ───────────────────────────────────────────────────
def generate_reply():
    # Build the prompt from chat_history
    prompt = "You are a helpful academic advisor.\n\n"
    for msg in chat_history:
        prompt += f"{msg['role']}: {msg['text']}\n"
    prompt += "Assistant: "

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_config = GenerationConfig(
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    out_ids = model.generate(
        **inputs,
        generation_config=gen_config,
    )[0]

    full = tokenizer.decode(out_ids, skip_special_tokens=True)
    assistant_and_extra = full[len(prompt):]
    reply = assistant_and_extra.split("\nUser:")[0].strip()
    return reply

# ─── 4) Flask App ──────────────────────────────────────────────────────────

chat_bp = Blueprint("chat", __name__, url_prefix="/chat")
@chat_bp.route("/")
def index():
    return render_template_string(open("templates/chat.html", encoding="utf-8").read())


@chat_bp.route("/api/history")
def get_history():
    return jsonify(history=chat_history)

@chat_bp.route("/api/chat", methods=["POST"])
def chat_api():
    data = request.get_json()
    user_text = data.get('message', '').strip()
    chat_history.append({'role': 'User', 'text': user_text})
    reply = generate_reply()
    chat_history.append({'role': 'Assistant', 'text': reply})
    return jsonify(reply=reply)









