# LLM Fine-Tuning and Attention Lab

This project explores two core ideas in modern NLP systems:

1. Parameter-efficient fine-tuning of language models using LoRA / QLoRA-style workflows.
2. Implementation and visualization of the scaled dot-product attention mechanism.

The work is implemented in a Jupyter notebook as part of an NLP / LLM architecture assignment.

## Project Overview

The notebook includes two main parts:

### Part 1 — Level-Adaptive Question Answering Fine-Tuning

In this part, I created a custom instruction-tuning dataset based on a filtered subset of the Databricks Dolly 15K dataset.

The goal was to teach models to answer the same type of question at different explanation levels:

- Child — simple and intuitive explanation
- Student — clear educational explanation with moderate detail
- Expert — more precise and technical explanation

I prepared different dataset formats for two model architectures:

- `HuggingFaceTB/SmolLM2-360M-Instruct` as a causal decoder-only model
- `google/flan-t5-small` as an encoder-decoder seq2seq model

Both models were fine-tuned using LoRA adapters. In a CUDA environment, the same workflow can be extended to true QLoRA with 4-bit quantization. In my local non-CUDA environment, I used a LoRA fallback while preserving the same parameter-efficient fine-tuning concept.

The models were evaluated before and after fine-tuning on a 20-example evaluation set.

### Part 2 — Understanding Attention

In this part, I implemented scaled dot-product attention from scratch using PyTorch:

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

I also visualized attention weights as heatmaps and ran two experiments:

1. Changing one word in a sentence and comparing the attention patterns.
2. Comparing different attention heads using separate projection matrices.

## Key Takeaways

- LoRA allows efficient adaptation by training only a small number of adapter parameters.
- Fine-tuning can improve formatting and response behavior, but it does not guarantee factual correctness.
- Small synthetic datasets and short training runs can lead to limited or inconsistent improvements.
- Attention heatmaps help build intuition for how tokens distribute focus across a sequence.
- Different attention heads can produce different attention patterns over the same input.

## Repository Contents

```text
From_Finetuning_to_Attention_Inside_LLMs.ipynb
README.md
requirements.txt
.gitignore
```

Generated datasets and LoRA adapter artifacts are not included in this repository. The assignment only requires the fully executed notebook with visible outputs and dataset previews.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Then open the notebook:

```bash
jupyter notebook From_Finetuning_to_Attention_Inside_LLMs.ipynb
```

For true 4-bit QLoRA training, a CUDA-compatible GPU environment is recommended.

## Notes

This notebook was developed in a local non-CUDA environment, so true 4-bit model loading was not available. The fine-tuning section uses LoRA as a fallback while explaining how the QLoRA path would work when CUDA is available.

## Skills Practiced

- Hugging Face Transformers
- PEFT / LoRA
- QLoRA concepts
- Instruction tuning dataset preparation
- Model evaluation before and after fine-tuning
- PyTorch attention implementation
- Attention heatmap visualization