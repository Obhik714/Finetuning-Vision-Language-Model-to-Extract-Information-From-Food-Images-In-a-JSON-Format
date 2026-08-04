from datasets import load_dataset
from .utils import format_data
import random
import pickle

raw_dataset=load_dataset('mrdbourke/FoodExtract-1k-Vision')

raw_dataset.save_to_disk('data/external/raw_dataset')

processed_data=[format_data(sample) for sample in raw_dataset['train']]

dataset_shuffled=random.sample(processed_data, k=len(processed_data))

train_split=round(0.8 * len(dataset_shuffled))

train_dataset=dataset_shuffled[:train_split]

test_dataset=dataset_shuffled[train_split:]

train_path='data/processed/train_dataset.pkl'

test_path='data/processed/test_dataset.pkl'

with open(train_path,'wb') as f:
    pickle.dump(train_dataset,f)

with open(test_path,'wb') as fl:
    pickle.dump(test_dataset,fl)