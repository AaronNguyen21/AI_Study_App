#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig
from peft import PeftModel

def load_model(model_dir="./study_model"):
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
    model = PeftModel.from_pretrained(base, model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.eos_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return model, tokenizer, device

def build_prompt(history, tokenizer, system_prompt="You are a helpful academic advisor."):

    prompt = system_prompt + "\n\n"
    for role, text in history:
        prompt += f"{role}: {text}\n"
    prompt += "Assistant: "
    # truncate if it grows too big:
    tokens = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
    if len(tokens) > 1024:
        # drop oldest user/assistant pair
        history.pop(0)
        return build_prompt(history, tokenizer, system_prompt)
    return prompt

def chat():
    model, tokenizer, device = load_model()
    history = []  # list of (role, message) pairs

    print("🎓 Academic Advisor Chatbot (type 'exit' to quit)\n")
    while True:
        user_in = input("You: ").strip()
        if user_in.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        history.append(("User", user_in))
        prompt = build_prompt(history, tokenizer)

        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        gen_config = GenerationConfig(
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            eos_token_id=None,
            pad_token_id=tokenizer.eos_token_id,
        )

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                generation_config=gen_config
            )[0]

        prompt_ids = inputs["input_ids"][0]
        generated_ids = out_ids[len(prompt_ids):].tolist()
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True)

        print(generated)

        history.append(("Assistant", generated))

if __name__ == "__main__":
    chat()
