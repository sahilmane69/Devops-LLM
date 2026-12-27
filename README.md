# OpsMind — DevOps LLM

A domain-specific language model fine-tuned on DevOps instruction–response examples using QLoRA. Built on **Qwen2.5-1.5B-Instruct** to explore practical DevOps assistance, parameter-efficient fine-tuning, and model evaluation.

**Model:** [whosaiman/OpsMind-DevOps-LLM](https://huggingface.co/whosaiman/OpsMind-DevOps-LLM)

## Features

- Instruction dataset preparation for Docker, Kubernetes, CI/CD and infrastructure troubleshooting
- 4-bit QLoRA training on a Kaggle GPU
- Base vs. fine-tuned inference comparison
- Local inference and FastAPI serving
- Published PEFT adapter and tokenizer on Hugging Face

## Results & Demonstration

### 1. Base vs. fine-tuned evaluation

| Model | Mean rubric score (out of 8) |
| --- | ---: |
| Base | 4.2 |
| Fine-tuned | 4.8 |

Exploratory evaluation on five test questions per model, scored with AI-assisted subjective ratings for correctness, commands, safety and clarity. These small-sample results are not a validated benchmark.

<img src="assets/model-comparison.png" alt="Kaggle evaluation output showing 4.2 for base and 4.8 for fine-tuned" width="640">

### 2. Fine-tuned inference

The uploaded Hugging Face adapter was loaded in Kaggle and tested with: **How do I troubleshoot CrashLoopBackOff in Kubernetes?**

<img src="assets/live-inference.png" alt="Actual model output answering the Kubernetes troubleshooting question" width="640">

### 3. Hugging Face model publication

The LoRA adapter, configuration and tokenizer are available in the model repository.

<img src="assets/huggingface-model.png" alt="Hugging Face repository showing published adapter files" width="640">

## Tech Stack

Python · PyTorch · Transformers · PEFT · BitsAndBytes · FastAPI · Hugging Face · Kaggle

## Project Structure

```text
Devops-LLM/
├── assets/          # Real project screenshots
├── data/            # Train, validation and test splits
├── prepare_data.py  # Dataset preparation
├── train.py         # Fine-tuning
├── evaluate.py      # Base vs. tuned evaluation
├── inference.py     # Model inference
├── common.py        # Model loading utilities
├── app.py           # FastAPI application
└── requirements.txt
```

## Limitations

This is an educational experiment with a small dataset. Responses may be inaccurate or incomplete; verify commands and recommendations before using them in production. The Hugging Face repository hosts weights, not a managed public inference API. Browser inference is not verified by the screenshots above.

Developed by Sahil Mane.
