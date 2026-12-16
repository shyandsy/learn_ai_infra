import torch
from transform import Transformer

def load_checkpoint(ckpt_path: str = "ckpt.pt", device: str | None = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    # PyTorch 2.6+ 推荐使用 weights_only=True；若字典里含非张量/列表等对象且报错，可按需调整
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]

    model = Transformer(
        batch_size=cfg["batch_size"],
        block_size=cfg["block_size"],
        v=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        device=device,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    token_to_id = ckpt["token_to_id"]
    vocab = ckpt["vocab"]
    id_to_token = {idx: tok for tok, idx in token_to_id.items()}
    return model, cfg, token_to_id, id_to_token, device

@torch.inference_mode()
def generate(model, prompt: str, token_to_id: dict, id_to_token: dict, block_size: int, device: str, max_new_tokens: int = 120):
    if not prompt:
        raise ValueError("prompt 不能为空，至少传入 1 个字符")

    unk_id = token_to_id.get("<unk>", 0)
    ids = [token_to_id.get(ch, unk_id) for ch in prompt]
    idx = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)

    for _ in range(max_new_tokens):
        # 截断超出 block_size 的历史上下文
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)          # (1, T_cond, V)
        next_logits = logits[:, -1, :]     # (1, V) 取最后一个位置的预测分布
        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)  # (1, 1) 采样，避免贪心死循环
        idx = torch.cat((idx, next_id), dim=1)

    return "".join(id_to_token[int(i)] for i in idx[0].tolist())

if __name__ == "__main__":
    model, cfg, token_to_id, id_to_token, device = load_checkpoint("ckpt.pt")
    out = generate(
        model=model,
        prompt="The ",
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        block_size=cfg["block_size"],
        device=device,
        max_new_tokens=250,
    )
    print(f"Loaded on {device} | config={cfg}")
    print("--- Generated ---")
    print(out)