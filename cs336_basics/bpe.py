import torch
import os
from torch import Tensor
import regex as re
import time
import pickle

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def train_bpe(input_path: str | os.PathLike,
              vocab_size: int,
              special_tokens: list[str],
              save_path: str | os.PathLike | None = None) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    with open(input_path, encoding="utf-8") as f:
        if save_path:
            os.makedirs(save_path, exist_ok=True)

        input_text = f.read()
        input_list: list[str] = [input_text]

        t0 = time.perf_counter()
        # Handle special tokens
        if special_tokens:
            input_list = re.split(
                "|".join(map(re.escape, special_tokens)), input_text)

        # Count pretokens
        pretoken_dict: dict[tuple[bytes, ...], int] = {}
        for input_split in input_list:
            for m in re.finditer(PAT, input_split):
                pretoken_bytes = tuple(bytes([byte])
                                       for byte in m.group().encode("utf-8"))
                pretoken_dict[pretoken_bytes] = pretoken_dict.get(
                    pretoken_bytes, 0) + 1
        t1 = time.perf_counter()
        print(f"pretokenization time: {t1 - t0:.2f}s")

        # Starting vocab
        vocab: dict[int, bytes] = {}
        for id in range(256):
            vocab[id] = bytes([id])

        for special_token in special_tokens:
            vocab[len(vocab)] = special_token.encode("utf-8")

        merges: list[tuple[bytes, bytes]] = []

        # Merge
        t2 = time.perf_counter()

        # Count pairs
        pair_dict: dict[tuple[bytes, bytes], int] = {}
        for pretoken, count in pretoken_dict.items():
            for pair in zip(pretoken, pretoken[1:]):
                pair_dict[pair] = pair_dict.get(pair, 0) + count

        while len(vocab) < vocab_size:

            # Find token to merge
            merge_pair = max(pair_dict.items(),
                             key=lambda p: (p[1], p[0]))[0]

            merges.append(merge_pair)
            merged_token = merge_pair[0] + merge_pair[1]
            vocab[len(vocab)] = merged_token

            new_pretoken_dict: dict[tuple[bytes, ...], int] = {}
            for pretoken, count in pretoken_dict.items():
                updated_pretoken_list = []
                i = 0

                affected: bool = False
                while i < len(pretoken):
                    if i + 1 < len(pretoken) and merge_pair == (pretoken[i], pretoken[i + 1]):
                        affected = True
                        updated_pretoken_list.append(merged_token)
                        i += 2
                    else:
                        updated_pretoken_list.append(pretoken[i])
                        i += 1

                # Update pair counts
                if affected:
                    for pair in zip(pretoken, pretoken[1:]):
                        pair_dict[pair] = pair_dict.get(pair, 0) - count
                    for pair in zip(updated_pretoken_list, updated_pretoken_list[1:]):
                        pair_dict[pair] = pair_dict.get(pair, 0) + count

                new_pretoken_dict[tuple(updated_pretoken_list)] = count

            pretoken_dict = new_pretoken_dict
        t3 = time.perf_counter()
        print(f"merging time: {t3 - t2:.2f}s")

        if save_path:
            with open(os.path.join(save_path, "vocab.pkl"), "wb") as f:
                pickle.dump(vocab, f)

            with open(os.path.join(save_path, "merges.pkl"), "wb") as f:
                pickle.dump(merges, f)

        return vocab, merges


if __name__ == "__main__":
    train_bpe("data/TinyStoriesV2-GPT4-train.txt",
              10000, ["<|endoftext|>"], save_path="output/")
