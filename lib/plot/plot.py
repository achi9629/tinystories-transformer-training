import json, math, os
import matplotlib.pyplot as plt # type: ignore

def load_jsonl(path):
    records = []
    with open(path, "r") as f:
        for line in f:
            records.append(json.loads(line))
    return records

def moving_average(x, window):
    if window <= 1:
        return x
    return [
        sum(x[max(0, i - window + 1):i + 1]) /
        (i - max(0, i - window + 1) + 1)
        for i in range(len(x))
    ]

def plot_training(log_path, smooth_window=1, dpi=300):
    
    plot_path = '/'.join(log_path.split('/')[:-2] + ['plots'])
    mode = log_path.split('/')[-1].split('.')[0]
    os.makedirs(plot_path, exist_ok=True)
    
    records = load_jsonl(log_path)

    tokens = []
    train_loss = []
    valid_tokens = []
    valid_loss = []
    train_ppl = []
    valid_ppl = []
    lr = []

    for r in records:
        t = r["tokens_seen"]
        l = r["train_loss"]

        tokens.append(t)
        train_loss.append(l)
        train_ppl.append(math.exp(l))
        lr.append(r["lr"])

        if r.get("valid_loss") is not None:
            vl = r["valid_loss"]
            valid_tokens.append(t)
            valid_loss.append(vl)
            valid_ppl.append(math.exp(vl))

    # Optional smoothing (moving average)
    train_loss = moving_average(train_loss, smooth_window)
    train_ppl = moving_average(train_ppl, smooth_window)

    # ---------- LOSS ----------
    plt.figure(figsize=(10, 6))
    plt.plot(tokens, train_loss, label="Train loss")
    plt.scatter(valid_tokens, valid_loss, label="Valid loss", color="orange", s=25)

    plt.xlabel("Tokens seen")
    plt.ylabel("Loss")
    plt.title("Loss vs Tokens")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_path, mode + 'loss_vs_tokens.png'), dpi=dpi)
    plt.show()
    plt.close()
    
    # ---------- PERPLEXITY ----------
    plt.figure(figsize=(10, 6))
    plt.plot(tokens, train_ppl, label="Train PPL")
    plt.scatter(valid_tokens, valid_ppl, label="Valid PPL", color="orange", s=25)

    plt.xlabel("Tokens seen")
    plt.ylabel("Perplexity")
    plt.title("Perplexity vs Tokens")
    plt.yscale("log")  # IMPORTANT
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_path, mode + 'ppl_vs_tokens.png'), dpi=dpi)
    plt.show()
    plt.close()

    # ---------- LR ----------
    plt.figure(figsize=(10, 4))
    plt.plot(tokens, lr)
    plt.xlabel("Tokens seen")
    plt.ylabel("Learning rate")
    plt.title("Learning Rate Schedule")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_path, mode + 'lr_vs_tokens.png'), dpi=dpi)
    plt.show()
    plt.close()