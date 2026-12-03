"""Pinned CodeBERT code-pair tokenization and truncation accounting."""

from collections import Counter

from .labels import LABELS


def encode_pair(tokenizer, student_code, reference_code, max_length=512):
    if not isinstance(student_code, str) or not isinstance(reference_code, str) or not reference_code.strip():
        raise ValueError("invalid code pair")
    return tokenizer(student_code, reference_code, max_length=max_length,
                     truncation="longest_first", padding=False,
                     return_attention_mask=True)


def count_truncation(tokenizer, records, max_length=512):
    counts = Counter()
    total = Counter()
    for record in records:
        student, reference = record["student_code"], record["reference_code"]
        # No source-code normalization. The untruncated pair includes 4 RoBERTa special tokens.
        full = tokenizer(student, reference, truncation=False, padding=False,
                         add_special_tokens=True, return_attention_mask=False)
        label = record["label"]
        total[label] += 1
        if len(full["input_ids"]) > max_length:
            counts[label] += 1
    return {LABELS[i]: {"rows": total[i], "truncated": counts[i]} for i in range(14)}


class CodePairDataset:
    def __init__(self, records, tokenizer, max_length=512):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        encoded = encode_pair(self.tokenizer, row["student_code"], row["reference_code"], self.max_length)
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
                "labels": row["label"], "row_index": row["row_index"]}


def collate_code_pairs(batch, tokenizer):
    import torch
    padded = tokenizer.pad({"input_ids": [r["input_ids"] for r in batch],
                            "attention_mask": [r["attention_mask"] for r in batch]},
                           padding=True, return_tensors="pt")
    return {"input_ids": padded["input_ids"], "attention_mask": padded["attention_mask"],
            "labels": torch.tensor([r["labels"] for r in batch], dtype=torch.long),
            "row_index": torch.tensor([r["row_index"] for r in batch], dtype=torch.long)}
