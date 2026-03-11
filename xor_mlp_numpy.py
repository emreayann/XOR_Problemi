import argparse

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv(sigmoid_x: np.ndarray) -> np.ndarray:
    return sigmoid_x * (1.0 - sigmoid_x)


def train_xor_mlp(
    *,
    seed: int = 7,
    hidden: int = 2,
    lr: float = 0.5,
    epochs: int = 20_000,
    print_every: int = 2_000,
) -> dict:
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)

    rng = np.random.default_rng(seed)

    W1 = rng.normal(loc=0.0, scale=1.0, size=(3, hidden))
    W2 = rng.normal(loc=0.0, scale=1.0, size=(hidden + 1, 1))

    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)

    history = {"loss": []}
    for epoch in range(1, epochs + 1):
        z1 = Xb @ W1
        a1 = sigmoid(z1)
        a1b = np.concatenate([a1, np.ones((a1.shape[0], 1))], axis=1)

        z2 = a1b @ W2
        yhat = sigmoid(z2)

        loss = float(np.mean((y - yhat) ** 2))
        history["loss"].append(loss)

        N = X.shape[0]
        dL_dyhat = (2.0 * (yhat - y)) / N
        dyhat_dz2 = sigmoid_deriv(yhat)
        dL_dz2 = dL_dyhat * dyhat_dz2

        dL_dW2 = a1b.T @ dL_dz2

        dL_da1b = dL_dz2 @ W2.T
        dL_da1 = dL_da1b[:, :hidden]
        da1_dz1 = sigmoid_deriv(a1)
        dL_dz1 = dL_da1 * da1_dz1

        dL_dW1 = Xb.T @ dL_dz1
        W2 -= lr * dL_dW2
        W1 -= lr * dL_dW1

        if print_every and (epoch == 1 or epoch % print_every == 0 or epoch == epochs):
            preds = (yhat >= 0.5).astype(int).reshape(-1)
            print(f"epoch={epoch:>6} loss={loss:.6f} preds={preds.tolist()}")

    return {"W1": W1, "W2": W2, "X": X, "y": y, "history": history}


def eval_xor_mlp(W1: np.ndarray, W2: np.ndarray) -> np.ndarray:
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    a1 = sigmoid(Xb @ W1)
    a1b = np.concatenate([a1, np.ones((a1.shape[0], 1))], axis=1)
    yhat = sigmoid(a1b @ W2)
    return yhat


def train_linear_baseline(seed: int = 7, lr: float = 0.2, epochs: int = 5_000) -> np.ndarray:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)

    rng = np.random.default_rng(seed)
    w = rng.normal(size=(3, 1))

    for _ in range(epochs):
        yhat = sigmoid(Xb @ w)
        eps = 1e-9
        yhat_clip = np.clip(yhat, eps, 1.0 - eps)
        grad = (Xb.T @ (yhat_clip - y)) / X.shape[0]
        w -= lr * grad

    return w


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--print-every", type=int, default=2_000)
    args = p.parse_args()

    print("=== Tek katmanli dogrusal baseline (lojistik regresyon) ===")
    w = train_linear_baseline(seed=args.seed)
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    yhat_lin = sigmoid(Xb @ w)
    preds_lin = (yhat_lin >= 0.5).astype(int).reshape(-1)
    print("tahmin olasiliklari:", np.round(yhat_lin.reshape(-1), 4).tolist())
    print("tahmin siniflari   :", preds_lin.tolist())

    print("\n=== 1 gizli katmanli MLP (sigmoid + backprop) ===")
    result = train_xor_mlp(
        seed=args.seed,
        hidden=args.hidden,
        lr=args.lr,
        epochs=args.epochs,
        print_every=args.print_every,
    )
    yhat = eval_xor_mlp(result["W1"], result["W2"])
    preds = (yhat >= 0.5).astype(int).reshape(-1)
    print("\nSon tahmin olasiliklari:", np.round(yhat.reshape(-1), 6).tolist())
    print("Son tahmin siniflari   :", preds.tolist())


if __name__ == "__main__":
    main()
