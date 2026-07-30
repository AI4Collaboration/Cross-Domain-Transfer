"""Build verl train/test parquet from a local OpenSciReasoning-*-20K jsonl.

The jsonl already embeds the option list and a "put the answer inside \\boxed{}"
instruction in the `input` field, and stores the gold option letter in
`expected_answer`. Reward is pure regex (see compute_score_mcq.py), so no verifier
model is needed.

Usage:
  python data_preprocess_opensci_physics.py \
      --jsonl /lustre-storage/fsx_2/user/jiaruiliu/cross-domain-transfer/OpenSciReasoning-Physics-20K/physics_20000.jsonl \
      --local-dir $DATA_DIR/opensci-physics \
      --val-size 200
"""
import os
import argparse
import datasets


REASON_HINT = "Please reason step by step, and put your final answer within \\boxed{}."


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True, help="Path to the local *_20000.jsonl file")
    parser.add_argument("--local-dir", default="~/opensci-physics")
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--data-source", default="opensci-physics")
    args = parser.parse_args()

    ds = datasets.load_dataset("json", data_files=args.jsonl, split="train")
    print(f"Loaded {len(ds)} rows. Columns: {ds.column_names}")

    split = ds.train_test_split(test_size=args.val_size, seed=42)
    train_dataset, test_dataset = split["train"], split["test"]
    print(f"Train: {len(train_dataset)}, Val: {len(test_dataset)}")

    def make_map_fn(split_name):
        def process_fn(example, idx):
            # `input` already contains the boxed-answer instruction + options.
            # Append the reasoning hint so the base model produces a chain first.
            question_raw = str(example["input"]).strip()
            question = question_raw + "\n\n" + REASON_HINT
            answer = str(example["expected_answer"]).strip().upper()
            return {
                "data_source": args.data_source,
                "prompt": [{"role": "user", "content": question}],
                "ability": "reasoning",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "split": split_name,
                    "index": idx,
                    "answer": answer,
                    "question": question_raw,
                    "domain": str(example.get("domain", "")),
                    "source_row_id": example.get("source_row_id"),
                },
            }

        return process_fn

    train_dataset = train_dataset.map(make_map_fn("train"), with_indices=True,
                                      remove_columns=train_dataset.column_names)
    test_dataset = test_dataset.map(make_map_fn("test"), with_indices=True,
                                    remove_columns=test_dataset.column_names)

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)
    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    print(f"Saved to {local_dir}/train.parquet and {local_dir}/test.parquet")
