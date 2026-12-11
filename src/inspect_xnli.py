from datasets import load_dataset

print("Loading Arabic XNLI...")
dataset = load_dataset("facebook/xnli", "ar")

print("\n=== Dataset splits ===")
print(dataset)

print("\n=== Features ===")
print(dataset["validation"].features)

label_names = dataset["validation"].features["label"].names
print("\n=== Labels ===")
for i, name in enumerate(label_names):
    print(f"{i}: {name}")

for split_name in dataset.keys():
    sample = dataset[split_name][0]

    print(f"\n=== First sample from: {split_name} ===")
    print("Premise:", sample["premise"])
    print("Hypothesis:", sample["hypothesis"])
    print("Label:", sample["label"], "-", label_names[sample["label"]])