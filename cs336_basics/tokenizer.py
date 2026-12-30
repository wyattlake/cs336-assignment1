import pickle
from typing import Self, Iterable, Iterator
import regex as re
from cs336_basics.bpe import PAT


class Tokenizer:
    def __init__(self,
                 vocab: dict[int, bytes],
                 merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None):

        # Create map from merge to idx
        self.merge_map: dict[tuple[bytes, bytes], int] = {}
        for i in range(len(merges)):
            self.merge_map[merges[i]] = i

        # Sort special tokens by len descending
        if special_tokens == None:
            special_tokens = []

        self.special_tokens = sorted(
            special_tokens, key=len, reverse=True)

        self.vocab_map = vocab
        self.vocab_encode_map: dict[bytes, int] = {}

        # Create a vocab map from token to idx
        for id, token_bytes in vocab.items():
            self.vocab_encode_map[token_bytes] = id

        # Add missing special tokens
        for special_token in self.special_tokens:
            if special_token.encode("utf-8") not in self.vocab_encode_map:
                new_id = len(self.vocab_map)
                new_token = special_token.encode(
                    "utf-8")
                self.vocab_encode_map[new_token] = new_id
                self.vocab_map[new_id] = new_token

    @classmethod
    def from_files(cls,
                   vocab_filepath: str,
                   merges_filepath: str,
                   special_tokens: list[str] | None = None) -> Self:
        with open(vocab_filepath, "rb") as fv:
            with open(merges_filepath, "rb") as fm:
                vocab = pickle.load(fv)
                merges = pickle.load(fm)
                return cls(vocab, merges, special_tokens)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for input_text in iterable:
            # Split up by special tokens first
            if self.special_tokens:
                input_list = re.split("(" +
                                      "|".join(map(re.escape, self.special_tokens)) + ")", input_text)
            else:
                input_list = [input_text]

            for i in range(len(input_list)):
                if i % 2 == 0:
                    if input_list[i]:
                        for m in re.finditer(PAT, input_list[i]):
                            pretoken = [bytes([b])
                                        for b in m.group().encode("utf-8")]

                            # Handle a single pretoken
                            merge_candidate: tuple[tuple[bytes, bytes], int] | None = (
                                (bytes([0]), bytes([0])), 0)
                            while merge_candidate:
                                merge_candidate = None

                                # Find earliest merge candidate
                                for pair in zip(pretoken, pretoken[1:]):
                                    if pair in self.merge_map:
                                        new_candidate_merge_idx = self.merge_map[pair]
                                        if (not merge_candidate) or (merge_candidate and new_candidate_merge_idx < merge_candidate[1]):
                                            merge_candidate = (
                                                pair, new_candidate_merge_idx)

                                # Merge left to right
                                if merge_candidate:
                                    new_pretoken = []
                                    j = 0
                                    while j < len(pretoken):
                                        if j + 1 < len(pretoken) and (pretoken[j], pretoken[j + 1]) == merge_candidate[0]:
                                            new_pretoken.append(
                                                merge_candidate[0][0] + merge_candidate[0][1])
                                            j += 2
                                        else:
                                            new_pretoken.append(pretoken[j])
                                            j += 1
                                    pretoken = new_pretoken

                            for token in pretoken:
                                yield self.vocab_encode_map[token]

                else:
                    # Odd means a special Token
                    yield self.vocab_encode_map[input_list[i].encode("utf-8")]

    def encode(self, text: str) -> list[int]:
        return list(self.encode_iterable([text]))

    def decode(self, ids: list[int]) -> str:
        decoded_bytes: bytes = b""
        for id in ids:
            decoded_bytes += self.vocab_map[id]

        return decoded_bytes.decode("utf-8", errors="replace")


if __name__ == "__main__":
    tokenizer = Tokenizer.from_files(
        "output/vocab.pkl", "output/merges.pkl", ["<|endoftext|>"])

    print(tokenizer.encode("hello world"))
