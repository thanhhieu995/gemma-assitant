from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
import torch
from peft import LoraConfig, get_peft_model, TaskType

# -------------------------
# Load tokenizer & base model
# -------------------------
model_name = "./gemma-3-270m-it"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map={"": "cpu"},       # Mac M1 CPU
    torch_dtype=torch.float32
)

# -------------------------
# Cấu hình LoRA
# -------------------------
lora_config = LoraConfig(
    r=8,                      # rank thấp → adapter nhỏ
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # áp dụng LoRA cho self-attention projection
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

# Wrap model với LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # kiểm tra số lượng param trainable

# -------------------------
# Load dataset
# -------------------------
dataset = load_dataset("json", data_files="./data.json")

# -------------------------
# Tokenize + tạo labels
# -------------------------
def tokenize(batch):
    text = [
        f"Instruction: {i}\nResponse: {r}"
        for i, r in zip(batch["instruction"], batch["response"])
    ]
    tokens = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=["instruction", "response"])

# -------------------------
# Training arguments
# -------------------------
training_args = TrainingArguments(
    output_dir="./gemma_lora_finetuned",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
    save_total_limit=3
)

# -------------------------
# Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset.get("test")
)

# -------------------------
# Train
# -------------------------
trainer.train()

# -------------------------
# Save LoRA weights + tokenizer
# -------------------------
model.save_pretrained("./gemma_lora_finetuned")
tokenizer.save_pretrained("./gemma_lora_finetuned")

print("✅ Training hoàn tất! Model LoRA đã lưu ở ./gemma_lora_finetuned")
