import os
import lzma
from tqdm import tqdm
import os

os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
import concurrent.futures
import random
def xz_files_in_dir(directory):
  files=[]
  for filename in os.listdir(directory):
    if filename.endswith('.xz') and os.path.isfile(os.path.join(directory, filename)):
      files.append(filename)
  return files
from datasets import load_dataset
from tqdm import tqdm

TOTAL_EXAMPLES = 1000
TRAIN_RATIO = 0.9

split_index = int(TOTAL_EXAMPLES * TRAIN_RATIO)

dataset = load_dataset(
    "Skylion007/openwebtext",
    split="train",
    streaming=True
)

# Collect the streamed examples first
examples = []

for i, example in enumerate(tqdm(dataset, total=TOTAL_EXAMPLES)):
    if i >= TOTAL_EXAMPLES:
        break
    examples.append(example["text"])

# Same logic as the tutorial
train_examples = examples[:split_index]
val_examples = examples[split_index:]

vocab = set()

# Process training data
with open("output_train.txt", "w", encoding="utf-8") as outfile:
    for text in tqdm(train_examples, total=len(train_examples)):
        outfile.write(text)
        characters = set(text)
        vocab.update(characters)

# Process validation data
with open("output_val.txt", "w", encoding="utf-8") as outfile:
    for text in tqdm(val_examples, total=len(val_examples)):
        outfile.write(text)
        characters = set(text)
        vocab.update(characters)

# Write vocab
with open("vocab.txt", "w", encoding="utf-8") as vfile:
    for char in vocab:
        vfile.write(char + "\n")
    