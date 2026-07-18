from datasets import load_dataset

print("Starting...")

ds = load_dataset("imdb", split="train[:100]")

print(ds)