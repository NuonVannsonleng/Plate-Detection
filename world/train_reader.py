"""Train the plate reader from random weights on the plates made by reader_data.py.

    python world/train_reader.py 24
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from reader import SLOTS, PlateReader, load_reader

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/reader"
SEED, BATCH, RATE, HELD = 42, 256, 1.5e-3, 4000          # HELD drawn plates are kept aside to notice memorising


def main(epochs, go_on=False):
    torch.manual_seed(SEED); np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    pictures = np.load(ROOT / "data/reader/pictures.npy", mmap_mode="r")      # stays on disk, it is almost 7 GB
    answers = torch.from_numpy(np.load(ROOT / "data/reader/answers.npy"))
    model = PlateReader().to(device)
    rate, log = RATE, []
    if go_on:                                            # keep the learned weights and take smaller steps
        model = load_reader(OUT, device)
        rate, log = RATE * .6, pd.read_csv(OUT / "training_log.csv").to_dict("records")
    done = len(log)
    steps = (len(pictures) - HELD) // BATCH
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=epochs * steps, pct_start=.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    loss_of = nn.CrossEntropyLoss(label_smoothing=.03)
    start = time.perf_counter()

    def prepare(rows, train):
        x = torch.from_numpy(pictures[np.sort(rows.numpy())]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1
        if train:                                        # new light, noise and small gaps every epoch
            b = len(x)
            x = x * (1 + .25 * (torch.rand(b, 1, 1, 1, device=device) - .5)) + .3 * (torch.rand(b, 3, 1, 1, device=device) - .5)
            x = x + torch.randn_like(x) * .06 * torch.rand(b, 1, 1, 1, device=device)
            for _ in range(2):
                i, y0, x0 = torch.randint(b, ()), torch.randint(80, ()), torch.randint(176, ())
                x[i::7, :, y0:y0 + 14, x0:x0 + 14] = 0
            x = torch.roll(x, tuple(int(v) for v in torch.randint(-3, 4, (2,))), (2, 3))
        return x, answers[rows.sort().values].to(device)

    for epoch in range(done + 1, done + epochs + 1):
        model.train()
        order, total = torch.randperm(len(pictures) - HELD) + HELD, 0.0
        for s in range(steps):
            x, y = prepare(order[s * BATCH:(s + 1) * BATCH], True)
            with torch.autocast(device, enabled=device == "cuda"):
                c, g, k = model(x)
                loss = loss_of(c.flatten(0, 1), y[:, :SLOTS].flatten()) + .5 * loss_of(g, y[:, SLOTS]) + .3 * loss_of(k, y[:, SLOTS + 1])
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser); scaler.update(); schedule.step()
            total += loss.detach()
        model.eval()
        with torch.no_grad():
            whole = region = country = places = 0
            for s in range(0, HELD, 500):
                x, y = prepare(torch.arange(s, s + 500), False)
                c, g, k = model(x)
                named = y[:, SLOTS] > 0
                whole += int((c.argmax(-1) == y[:, :SLOTS]).all(1).sum()); country += int((k.argmax(-1) == y[:, -1]).sum())
                region += int((g.argmax(-1) == y[:, SLOTS])[named].sum()); places += int(named.sum())
        log.append(dict(epoch=epoch, loss=float(total) / steps, drawn_whole_number=whole / HELD, drawn_region=region / places, drawn_country=country / HELD))
        pd.DataFrame(log).to_csv(OUT / "training_log.csv", index=False)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, OUT / "plate_reader.pt")
        print("  ".join(f"{k} {v:.3f}" if k != "epoch" else f"epoch {v:2d}" for k, v in log[-1].items()), f" {time.perf_counter() - start:.0f}s", flush=True)
    (OUT / "training_settings.json").write_text(json.dumps(dict(
        start="random weights, nothing pre-trained", parameters=sum(p.numel() for p in model.parameters()), training_plates=len(pictures) - HELD, epochs=epochs, epochs_before=done,
        saved="last epoch", batch=BATCH, learning_rate=rate, seed=SEED, minutes=round((time.perf_counter() - start) / 60, 1),
        device=torch.cuda.get_device_name(0) if device == "cuda" else "CPU"), indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] == ["continue"])
