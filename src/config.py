import torch

CHECKPOINT='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'

MODEL_KWARGS=dict(
    attn_implementation='eager',
    dtype=torch.bfloat16,
    device_map='auto'
)

EPOCHS=5
