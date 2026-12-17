from prepare import Prepare
from transform import Transformer
import torch
import torch.nn.functional as F
import time

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

BATCH_SIZE = 128 #64
BLOCK_SIZE = 256 # 1024
D_MODEL = 256
N_HEAD = 8
N_LAYER = 8

MAX_STEPS = 10000

def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()

if __name__ == '__main__':
    prepare = Prepare("input.txt", 
        B=BATCH_SIZE, 
        T=BLOCK_SIZE)
    
    tr_loader, val_loader = prepare.tr_dl(), prepare.val_dl()
    V = prepare.vocab_size()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    model = Transformer(
        batch_size=BATCH_SIZE, 
        block_size=BLOCK_SIZE, 
        v=V,    
        d_model=D_MODEL, 
        n_head=N_HEAD, 
        n_layer=N_LAYER, 
        device=device)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    total_steps = len(tr_loader)
    t_start = time.perf_counter()
    t_interval = t_start

    timing_state = {
        "data_loading": 0,
        "forward": 0,
        "loss_computation": 0,
        "backward": 0,
        "weight_updates": 0,
    }

    loader_iter = iter(tr_loader)
    total_steps = len(tr_loader)

    for step in range(total_steps):
        if step > MAX_STEPS:
            print(f"max step {MAX_STEPS} riched!")
            break

        # batch data
        data_start = time.perf_counter()
        (x, y) = next(loader_iter)
        x, y = x.to(device), y.to(device)
        sync(device)
        data_end = time.perf_counter()
        timing_state["data_loading"] += data_end - data_start

        optimizer.zero_grad()

        # forward
        forward_start = time.perf_counter()
        logits = model(x)
        sync(device)
        forward_end = time.perf_counter()
        timing_state["forward"] += forward_end - forward_start

        B, T, V = logits.shape

        # loss
        loss_start = time.perf_counter()
        loss = F.cross_entropy(logits.view(B*T, V), y.view(B * T))
        sync(device)
        loss_end = time.perf_counter()
        timing_state["loss_computation"] += loss_end - loss_start

        # backward
        backward_start = time.perf_counter()
        loss.backward()
        sync(device)
        backward_end = time.perf_counter()
        timing_state["backward"] += backward_end - backward_start

        weight_updates_start = time.perf_counter()
        optimizer.step()
        sync(device)
        weight_updates_end = time.perf_counter()
        timing_state["weight_updates"] += weight_updates_end - weight_updates_start

        if step % 10 == 0:
            sync(device)
            now = time.perf_counter()
            dt_10 = now - t_interval
            dt_total = now - t_start

            done_steps = step + 1
            pct = 100.0 * done_steps / total_steps
            avg_step_time = dt_total / done_steps
            eta_sec = avg_step_time * (total_steps - done_steps)

            print(
                f"step {step:4d}/{total_steps} ({pct:5.1f}%) | "
                f"loss: {loss.item():.4f} | "
                f"10-step: {dt_10:.2f}s | "
                f"elapsed: {dt_total:.1f}s | eta: {eta_sec:.1f}s"
            )
            t_interval = now

    sync(device)

    total = time.perf_counter() - t_start

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": prepare.vocabulary,
            "token_to_id": prepare.token_to_id,
            "config": {
                "batch_size": BATCH_SIZE,
                "block_size": BLOCK_SIZE,
                "vocab_size": V,
                "d_model": D_MODEL,
                "n_head": N_HEAD,
                "n_layer": N_LAYER,
            },
        },
        "ckpt.pt",
    )

    print(f"Saved ckpt.pt")
    print(f"Total training time {total:.2f}s")
    print(f"Detailed Breakdown: ")
    print(f"\tdata_loading:\t\t{timing_state["data_loading"]:.2f}" 
          f"({timing_state["data_loading"]/total*100:.2f}%)")
    print(f"\tforward:\t\t{timing_state["forward"]:.2f}" 
          f"({timing_state["forward"]/total*100:.2f}%)")
    print(f"\tloss_computation:\t{timing_state["loss_computation"]:.2f}"
          f"({timing_state["loss_computation"]/total*100:.2f}%)")
    print(f"\tbackward:\t\t{timing_state["backward"]:.2f}"
          f"({timing_state["backward"]/total*100:.2f}%)")
    print(f"\tweight_updates:\t\t{timing_state["weight_updates"]:.2f}"
          f"({timing_state["weight_updates"]/total*100:.2f}%)")
    others = total - timing_state["data_loading"] \
        - timing_state["forward"] - timing_state["loss_computation"] \
        - timing_state["backward"] - timing_state["weight_updates"]
    print(f"\tothers:\t\t\t{others:.2f} ({others/total*100:.2f}%)")