# VLM Food Recognition & Alignment

This repository contains the finetuning pipeline for a Vision-Language Model (VLM) specialized in food detection and dish breakdown. The model evaluates an image to determine if it contains food and subsequently extracts the dish title alongside specific food and drink components.

## 🚀 Architecture & Approach

- **Frozen Vision Encoder**: The base vision layers are completely frozen during training to retain pre-trained spatial and object representations, saving VRAM and compute.
- **Head Alignment**: Only the projection layer is finetuned. This aligns the visual features with the language model's embedding space to generate strict structured outputs.
- **Prompt Engineering**: Utilizes a strict System Message and User Prompt template to force the VLM to output a consistent dictionary/JSON structure.

## 📂 Project Structure

```text
├── data/                  # Image datasets and JSONL annotation files
├── models/                # Saved projection head weights
├── reports/               # Training metrics and visualizations
├── src/                   
│   ├── modeling/          # Core model training and inference
│   │   ├── __init__.py
│   │   ├── predict.py     # Evaluation and model inference
│   │   └── train.py       # Alignment training loop
│   ├── __init__.py
│   ├── config.py          # Model configuration and hyperparameters
│   ├── dataset.py         # Image preprocessing and data loading
│   ├── plots.py           # Visualization and reporting scripts
│   ├── prompt.py          # System messages and formatting templates
│   └── utils.py           # General helper functions
├── .gitignore             # Git ignore rules
├── .python-version        # Python version specification
├── pyproject.toml         # Project dependencies
└── README.md              # Project documentation
```

## 🧠 Dataset & Prompt Format

The model is trained using specific conversational templates. 

**System Message:** 
`You are an expert food and drink extractor.
You provide structured data to visualize inputs classifying them as edible food/drink or not.
As well as titling the image with simple food drink related caption.
Finally you extract any and all visible food/drink items to lists.`

**User Prompt:**
`<image>
Classify the given input into food or not and if edible food or drink items are present, extract those to a list. If no food/drink items are visible, return empty lists.

Only return valid JSON in the following form:
```json
{
  'is_food': 0, # int - 0 or 1 based on whether food/drinks are present (0 = no foods visible, 1 = foods visible)
  'image_title': '', # str - short food-related title for what foods/drinks are visible in the image, leave blank if no foods present
  'food_items': [], # list[str] - list of visible edible food item nouns
  'drink_items': [] # list[str] - list of visible edible drink item nouns
}
```
`

### Example Output
When passed an image of a cheese board, the finetuned head aligns the visual features to produce this exact structure:
```python
{
    'is_food': 1, 
    'image_title': 'cheese plate', 
    'food_items': ['toast', 'herb garnish', 'dipping sauce', 'cheese wedge'], 
    'drink_items': []
}
```

## 🛠️ Freezing the Vision Layer (PyTorch)

Inside the modeling setup, the vision tower is locked down before the optimizer is initialized:

```python
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

# Load the base VLM
model = AutoModelForImageTextToText.from_pretrained("your-base-vlm-path")

# Freeze the entire vision tower
for param in model.model.vision_model.parameters():
    param.requires_grad = False


print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
```

## ⚙️ Training

To begin the head alignment process using your structured dataset, run the training script from the modeling directory:
```bash
python -m src.modeling.train
```