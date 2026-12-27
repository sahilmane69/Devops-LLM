import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

def get_tokenizer(path=MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def load_base():

    if torch.cuda.is_available():
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quant,
            torch_dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="eager",
        )

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    dtype = torch.float16 if device == "mps" else torch.float32

    print(f"Using device: {device}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        attn_implementation="eager",
    )

    return model.to(device)

    if not torch.cuda.is_available():
        raise RuntimeError("This project requires a CUDA GPU for 4-bit loading.")
    dtype = torch.float16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant,
        torch_dtype=dtype,
        device_map={"": 0},
    )
    return model

def generate_answer(model, tokenizer, messages, max_new_tokens=256):
    model.eval()
    # Qwen chat format inserts role separators and assistant header.
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    answer_ids = output[0, input_ids.shape[1]:]
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
