import torch
import random
import pickle
from transformers import pipeline, AutoProcessor
from src.config import CHECKPOINT
ft_model=pipeline('image-text-to-text',model='models/finetuned_model',dtype=torch.bfloat16)
processor=AutoProcessor.from_pretrained(CHECKPOINT)
ft_model.model.generation_config.do_sample=False
ft_model.model.generation_config.pad_token_id=processor.tokenizer.eos_token_id

with open('data/processed/test_dataset.pkl') as f:
  test_dataset=pickle.load(f)

random_val_sample = random.choice(test_dataset)
random_val_sample_model_input = random_val_sample["messages"][1]
random_val_sample_image = random_val_sample_model_input["content"][0]["image"]
random_val_sample_model_output = random_val_sample["messages"][-1]

output = ft_model(text=[random_val_sample_model_input],
                         max_new_tokens=256)
output_text = output[0]["generated_text"][-1]["content"]

print(f"\n[INFO] Generated output text from fine-tuned model:\n{output_text}\n")