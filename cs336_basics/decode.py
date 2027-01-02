import argparse

import torch

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train import default_device
from cs336_basics.transformer import Transformer

EOS = "<|endoftext|>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate text from a trained checkpoint. The model is rebuilt from the config saved in the checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    files = parser.add_argument_group("checkpoint and tokenizer")
    files.add_argument("--checkpoint", type=str, required=True,
                       help="e.g. data/checkpoints/ckpt_39999.pt")
    files.add_argument("--vocab_path", type=str, default="output/vocab.pkl")
    files.add_argument("--merges_path", type=str, default="output/merges.pkl")

    gen = parser.add_argument_group("generation")
    gen.add_argument("--max_seq_length", type=int, default=256,
                     help="total tokens, prompt included")
    gen.add_argument("--temp", type=float, default=1.0, help="0 = greedy")
    gen.add_argument("--top_p", type=float, default=None)
    gen.add_argument("--no_stop", action="store_true",
                     help=f"keep generating past {EOS}")
    gen.add_argument("--device", type=str, default=default_device())

    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(args.vocab_path, args.merges_path, [EOS])
    eos_id = tokenizer.encode(EOS)[0]

    device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    if "config" not in checkpoint:
        parser.error(
            f"{args.checkpoint} has no saved config; it was written before train.py started saving one")
    config = checkpoint["config"]
    model = Transformer(
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        num_layers=config["num_layers"],
        rope_theta=config["rope_theta"],
        device=device,
        dtype=torch.float32,
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"loaded {args.checkpoint} (iteration {checkpoint['iteration']}) on {args.device}: "
          f"d_model={config['d_model']} layers={config['num_layers']} heads={config['num_heads']} "
          f"d_ff={config['d_ff']} context={config['context_length']}")

    while True:
        try:
            prompt = input(">> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # an empty prompt would give the model nothing to condition on, so start from the document separator
        prompt_ids = tokenizer.encode(prompt) if prompt else [eos_id]
        out_ids = model.decode(
            torch.tensor(prompt_ids, device=device),
            stop_idx=None if args.no_stop else eos_id,
            max_seq_length=args.max_seq_length,
            temp=args.temp,
            top_p=args.top_p,
        )
        # print only the continuation, without the stop token
        new_ids = [i for i in out_ids[len(prompt_ids):] if i != eos_id]
        print(prompt + tokenizer.decode(new_ids)
              if prompt else tokenizer.decode(new_ids).lstrip())
