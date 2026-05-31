from transformers import AutoModel
from peft import get_peft_model, LoraConfig
model=AutoModel.from_pretrained("bert-base-uncased")
lora = LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value", "key", "dense"])
w=get_peft_model (model,lora)

    
trainable = sum(p.numel() for p in w.parameters() if p.requires_grad)
total = sum(p.numel() for p in w.parameters())
print(f"Trainable: {trainable:,}")
print(f"Total: {total:,}")
print(f"Trainable %: {100 * trainable / total:.2f}%")