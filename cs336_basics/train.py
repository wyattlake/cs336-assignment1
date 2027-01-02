import argparse
import os
import typing
import numpy as np
import torch
from cs336_basics.transformer import Transformer
from cs336_basics.data import get_batch
from cs336_basics.loss import cross_entropy_logits
from cs336_basics.optimizers import AdamW
from cs336_basics.lr import cosine_with_warmup_lr
from cs336_basics.misc import save_checkpoint, gradient_clipping


def train(
    max_iters: int,
    train_path: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    val_path: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    batch_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    vocab_size: int,
    lr_max: float,
    lr_min: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
    weight_decay: float,
    beta1: float,
    beta2: float,
    grad_clip: bool,
    max_l2_norm: float,
    log_every: int,
    val_every: int,
    val_iters: int,
    checkpoint_every: int,
    out_dir: str | os.PathLike | None,
    device_str: str,
    config: dict | None = None,
):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    train_data = np.load(train_path, mmap_mode="r")
    val_data = np.load(val_path, mmap_mode="r")

    device = torch.device(device_str)
    transformer = Transformer(d_model, num_heads, d_ff, vocab_size,
                              context_length, num_layers, rope_theta, device, dtype=torch.float32)

    optimizer = AdamW(transformer.parameters(), lr=lr_max,
                      weight_decay=weight_decay, betas=(beta1, beta2))

    train_loss_sum = 0.
    for it in range(max_iters):
        batch = get_batch(train_data, batch_size, context_length, device_str)

        logits = transformer(batch[0])
        loss = cross_entropy_logits(logits, batch[1])
        train_loss_sum += loss.item()
        loss.backward()

        if grad_clip:
            gradient_clipping(transformer.parameters(),
                              max_l2_norm, device=device)

        for group in optimizer.param_groups:
            group["lr"] = cosine_with_warmup_lr(
                it, lr_max, lr_min, warmup_iters, cosine_cycle_iters)

        optimizer.step()
        optimizer.zero_grad()

        if (it + 1) % log_every == 0:
            print(f"{it} Train Loss: ", train_loss_sum / log_every)
            train_loss_sum = 0.

        if (it + 1) % val_every == 0:
            with torch.no_grad():
                val_loss_sum = 0.
                for _ in range(val_iters):
                    batch = get_batch(val_data, batch_size,
                                      context_length, device_str)
                    logits = transformer(batch[0])
                    val_loss_sum += cross_entropy_logits(
                        logits, batch[1]).item()
                print(f"{it} Eval Loss: ", val_loss_sum / val_iters)

        if (it + 1) % checkpoint_every == 0 and out_dir is not None:
            save_checkpoint(transformer, optimizer, it,
                            os.path.join(out_dir, f"ckpt_{it}.pt"), config)
            print(f"{it} Checkpoint saved")

    if out_dir and max_iters % checkpoint_every != 0:
        save_checkpoint(transformer, optimizer, max_iters - 1,
                        os.path.join(out_dir, f"ckpt_{max_iters - 1}.pt"), config)
        print(f"{max_iters - 1} Checkpoint saved")


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a Transformer LM. Model defaults are the handout's TinyStories config (section 7.2); "
        "run-length defaults are a short smoke test.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    run = parser.add_argument_group("run length")
    run.add_argument("--max_iters", type=int, default=200,
                     help="number of optimizer steps (batches)")

    data = parser.add_argument_group("data")
    data.add_argument("--train_path", type=str,
                      default="data/tinystories_train.npy", help="token ids saved with np.save")
    data.add_argument("--val_path", type=str, default="data/tinystories_valid.npy",
                      help="token ids saved with np.save")
    data.add_argument("--batch_size", type=int, default=32)
    data.add_argument("--context_length", type=int, default=256)

    model = parser.add_argument_group("model")
    model.add_argument("--vocab_size", type=int, default=10000)
    model.add_argument("--d_model", type=int, default=512)
    model.add_argument("--num_layers", type=int, default=4)
    model.add_argument("--num_heads", type=int, default=16)
    model.add_argument("--d_ff", type=int, default=1344)
    model.add_argument("--rope_theta", type=float, default=10000.0)

    opt = parser.add_argument_group("optimizer and schedule")
    opt.add_argument("--lr_max", type=float, default=1e-3)
    opt.add_argument("--lr_min", type=float, default=1e-4)
    opt.add_argument("--warmup_iters", type=int, default=None,
                     help="default: 5%% of max_iters")
    opt.add_argument("--cosine_cycle_iters", type=int,
                     default=None, help="default: max_iters")
    opt.add_argument("--weight_decay", type=float, default=0.1)
    opt.add_argument("--beta1", type=float, default=0.9)
    opt.add_argument("--beta2", type=float, default=0.95)
    opt.add_argument("--grad_clip", action=argparse.BooleanOptionalAction,
                     default=True, help="use --no-grad_clip to disable")
    opt.add_argument("--max_l2_norm", type=float, default=1.0)

    io = parser.add_argument_group("logging, eval and checkpoints")
    io.add_argument("--log_every", type=int, default=10)
    io.add_argument("--val_every", type=int, default=50)
    io.add_argument("--val_iters", type=int, default=10,
                    help="batches averaged per validation")
    io.add_argument("--checkpoint_every", type=int, default=100)
    io.add_argument("--out_dir", type=str, default="data/checkpoints",
                    help="pass '' to disable checkpoints")
    io.add_argument("--device", dest="device_str",
                    type=str, default=default_device())

    args = parser.parse_args()

    if args.warmup_iters is None:
        args.warmup_iters = max(1, args.max_iters // 20)
    if args.cosine_cycle_iters is None:
        args.cosine_cycle_iters = args.max_iters
    if args.cosine_cycle_iters <= args.warmup_iters:
        parser.error("cosine_cycle_iters must be greater than warmup_iters")
    if not args.out_dir:
        args.out_dir = None

    tokens = args.batch_size * args.context_length * args.max_iters
    print(f"device={args.device_str}  steps={args.max_iters:,}  tokens={tokens:,}  "
          f"warmup={args.warmup_iters}  cosine_cycle={args.cosine_cycle_iters}")

    config = dict(vars(args))
    train(**config, config=config)
