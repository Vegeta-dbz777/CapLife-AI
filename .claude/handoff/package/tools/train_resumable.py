"""The built-in model's training (caplife.six_rul.train), resumable: each network's fit saves a checkpoint after
every epoch (weights, optimizer, scheduler, best state, random-number state), and a rerun picks up where it stopped.
The simulated fleets are seeded, so a rerun regenerates them identically. Usage: train_resumable.py OUT_DIR"""
import math, os, pickle, sys
from pathlib import Path
import numpy as np, torch
from caplife import six_rul as m

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
calls = {"n": 0}


def fit(net, loss_fn, train_data, val, key, rng, epochs):
    calls["n"] += 1
    ckpt = OUT / f"checkpoint_{calls['n']}_{key}.pt"
    keep_val = m._random_masks(rng, len(val["x"]))
    cond_val = m._random_condition_masks(rng, len(val["x"]))
    x_v, t_v = m.rescale_time(m.hide_indicators(val["x"], keep_val, cond_val, val["varying"]),
                              m._targets(val, key, cond_val).copy(), key, cond_val, rng)
    x_v, t_v, k_v = torch.from_numpy(x_v), torch.from_numpy(t_v), torch.from_numpy(keep_val)
    x_train = train_data["x"]
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)
    best, best_state, stale, best_epoch, start, done = math.inf, None, 0, 0, 0, False
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        net.load_state_dict(state["net"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); rng.bit_generator.state = state["rng"]
        best, best_state, stale, best_epoch, start, done = (state[k] for k in
                                                            ("best", "best_state", "stale", "best_epoch", "epoch", "done"))
        print(f"resumed {ckpt.name} at epoch {start} (done={done})", file=sys.stderr, flush=True)
    for epoch in range(start, epochs):
        if done:
            break
        net.train()
        keep = m._random_masks(rng, len(x_train))
        conditions = m._random_condition_masks(rng, len(x_train))
        x_t, t_t = m.rescale_time(m.hide_indicators(x_train, keep, conditions, train_data["varying"]),
                                  m._targets(train_data, key, conditions).copy(), key, conditions, rng)
        x_t, t_t, k_t = torch.from_numpy(x_t), torch.from_numpy(t_t), torch.from_numpy(keep)
        for batch in torch.from_numpy(rng.permutation(len(x_t))).split(512):
            optimizer.zero_grad()
            loss = loss_fn(net(x_t[batch]), t_t[batch], k_t[batch])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(x_v), t_v, k_v))
        scheduler.step(val_loss)
        print(f"{key} epoch {epoch + 1}: validation {val_loss:.5f}", file=sys.stderr, flush=True)
        if val_loss < best - 1e-5:
            best, best_state, stale, best_epoch = val_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0, epoch + 1
        else:
            stale += 1
            done = stale >= 12
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "rng": rng.bit_generator.state, "best": best, "best_state": best_state, "stale": stale,
                    "best_epoch": best_epoch, "epoch": epoch + 1, "done": done or epoch + 1 >= epochs}, tmp)
        os.replace(tmp, ckpt)
    net.load_state_dict(best_state)
    net.eval()
    return best, best_epoch


m._fit = fit
epochs = 80
if os.environ.get("TINY"):  # a quick check of the resuming
    m.SPLITS = {"train": (60, 101, True, 0.0), "validation": (20, 202, True, 0.0), "calibration": (40, 303, True, 0.5),
                "test": (40, 404, False, 0.0), "test_custom": (40, 505, True, 0.5)}
    epochs = int(os.environ["TINY"])
meta = m.train(OUT, epochs=epochs)
print("finished", meta["test_metrics"]["neural_calibrated"], file=sys.stderr, flush=True)
