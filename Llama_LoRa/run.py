#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig
from peft import PeftModel

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

    # 4-bit QLoRA config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    # Load base + adapters
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, "./study_model")
    model.eval().to(device)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("./study_model", use_fast=True)
    tokenizer.pad_token_id    = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.eos_token_id

    # Prompt
    prompt = (
        """\
        IGNORE ALL PREVIOUS INSTRUCTIONS.

        You are ONLY an academic‐study‐planner.  
        **Answer in exactly this format (no paragraphs):**

        Hours per week: <number> hours  
        Plan:
        - <step 1>
        - <step 2>
        - <step 3>

        Now, here is the student profile:
        • Current GPA: 3.0  
        • Desired GPA: 3.1  
        • Timeframe: 1 month  

        Give me your answer:
        """
    )
    inputs    = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_ids = inputs["input_ids"][0]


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

    gen_ids = out_ids[len(prompt_ids):].tolist()
    reply   = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    print(reply)


if __name__ == "__main__":
    main()