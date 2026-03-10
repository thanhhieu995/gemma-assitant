from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import PeftModel
import torch

# -------------------------
# Config
# -------------------------
BASE_MODEL = "./gemma-3-270m-it"
LORA_MODEL = "./gemma_lora_finetuned"
EVAL_FILE = "./eval.json"
MAX_LENGTH = 256

# -------------------------
# Load dataset
# -------------------------
dataset = load_dataset("json", data_files=EVAL_FILE)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)

def tokenize(batch):
    text = [
        f"Instruction: {i}\nResponse: {r}"
        for i, r in zip(batch["instruction"], batch["response"])
    ]
    tokens = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=["instruction", "response"])

# -------------------------
# Function tính loss
# -------------------------
def evaluate_model(model, name=""):
    training_args = TrainingArguments(
        output_dir="./tmp_eval_" + name,
        per_device_eval_batch_size=2,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=tokenized_dataset["train"],
    )
    results = trainer.evaluate()
    print(f"✅ {name} Eval loss:", results["eval_loss"])

# -------------------------
# Eval base model
# -------------------------
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32, device_map={"": "cpu"})
evaluate_model(base_model, "Base")

# -------------------------
# Eval fine-tuned (base + LoRA)
# -------------------------
ft_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32, device_map={"": "cpu"})
ft_model = PeftModel.from_pretrained(ft_base, LORA_MODEL)
evaluate_model(ft_model, "Fine-tuned")
