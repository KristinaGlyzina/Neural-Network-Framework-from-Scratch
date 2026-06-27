import os
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

data, meta = arff.loadarff('EEG Eye State.arff')
dataFrame = pd.DataFrame(data)
target_column = dataFrame.columns[-1]
dataFrame[target_column] = dataFrame[target_column].str.decode("utf-8").astype("int64")

X_df = dataFrame.drop(columns=target_column).copy()
y = dataFrame[target_column].to_numpy(dtype="int64")

X_train_df, X_test_df, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42, stratify=y)

median_value = X_train_df.median().fillna(0)
X_train_df = X_train_df.fillna(median_value)
X_test_df = X_test_df.fillna(median_value)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_df).astype("float32")
X_test = scaler.transform(X_test_df).astype("float32")

Y_train = np.eye(len(np.unique(y)), dtype="float32")[y_train]
Y_test = np.eye(len(np.unique(y)), dtype="float32")[y_test]


class Dense:
    def __init__(self, input_dim, output_dim):
        self.W = (np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)).astype(np.float32)
        self.b = np.zeros((1, output_dim), dtype=np.float32)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x): self.x = x; return x @ self.W + self.b

    def backward(self, grad_out):
        self.dW[...] = self.x.T @ grad_out
        self.db[...] = np.sum(grad_out, axis=0, keepdims=True)
        dx = grad_out @ self.W.T
        return dx

    def params(self): return [self.W, self.b]

    def grads(self): return [self.dW, self.db]


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_out): return grad_out * self.mask


class Identity:
    def forward(self, x): return x

    def backward(self, grad_out): return grad_out


class Tanh:
    def forward(self, x): self.y = np.tanh(x); return self.y

    def backward(self, grad_out): return grad_out * (1 - self.y ** 2)


class SoftArgMaxCrossEntropy:
    def forward(self, logits, targets_onehot):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        self.probs = exp_values / exp_values.sum(axis=1, keepdims=True)
        self.targets = targets_onehot
        logsumexp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - logsumexp

        self.probs = np.exp(log_probs)
        return -(targets_onehot * log_probs).sum(axis=1).mean()

    def backward(self):
        return (self.probs - self.targets) / len(self.targets)


class Adam:
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.first_moment = [np.zeros_like(param) for param, grad in parameters]
        self.second_moment = [np.zeros_like(param) for param, grad in parameters]
        self.step_count = 0

    def step(self):
        self.step_count += 1

        for i, (param, grad) in enumerate(self.parameters):
            self.first_moment[i] = self.beta1 * self.first_moment[i] + (1 - self.beta1) * grad
            self.second_moment[i] = self.beta2 * self.second_moment[i] + (1 - self.beta2) * (grad ** 2)

            corrected_first = self.first_moment[i] / (1 - self.beta1 ** self.step_count)
            corrected_second = self.second_moment[i] / (1 - self.beta2 ** self.step_count)

            param -= self.lr * corrected_first / (np.sqrt(corrected_second) + self.eps)


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers: x = layer.forward(x)
        return x

    def backward(self, grad_out):
        for layer in reversed(self.layers): grad_out = layer.backward(grad_out)
        return grad_out

    def params(self):
        result = []
        for layer in self.layers:
            if hasattr(layer, "params"): result.extend(layer.params())
        return result

    def grads(self):
        result = []
        for layer in self.layers:
            if hasattr(layer, "grads"): result.extend(layer.grads())
        return result

    def params_and_grads(self):
        return list(zip(self.params(), self.grads()))


class Residual:
    def __init__(self, layer):
        self.layer = layer

    def forward(self, x):
        self.x = x
        return x + self.layer.forward(x)

    def backward(self, grad_out): return grad_out + self.layer.backward(grad_out)

    def params(self): return self.layer.params() if hasattr(self.layer, 'params') else []

    def grads(self): return self.layer.grads() if hasattr(self.layer, 'grads') else []


class RBFDense:
    def __init__(self, input_dim, output_dim, gamma=1.0):
        self.W = np.random.randn(input_dim, output_dim).astype(np.float32) * 0.1
        self.b = np.zeros((1, output_dim), dtype=np.float32)
        self.gamma = np.float32(gamma)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        self.diff = x[:, np.newaxis, :] - self.W.T[np.newaxis, :, :]
        self.sq = (self.diff ** 2).sum(axis=2)
        self.out = np.exp(-self.gamma * self.sq)
        return self.out + self.b

    def backward(self, grad_out):
        coef = grad_out * self.out * (-2.0 * self.gamma)
        self.dW[...] = -(self.diff * coef[:, :, None]).sum(axis=0).T
        self.db[...] = np.sum(grad_out, axis=0, keepdims=True)
        dx = (coef[:, :, np.newaxis] * self.diff).sum(axis=1)
        return dx.astype(np.float32)

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]


def compute_model_accuracy(logits, y_true):
    y_pred = np.argmax(logits, axis=1)
    return np.mean(y_pred == y_true)


def evaluate(model, X, Y, y_true, criterion, batch_size=32):
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    for start in range(0, len(X), batch_size):
        X_batch = X[start:start + batch_size]
        Y_batch = Y[start:start + batch_size]
        y_batch = y_true[start:start + batch_size]

        logits = model.forward(X_batch)
        loss = criterion.forward(logits, Y_batch)
        acc = compute_model_accuracy(logits, y_batch)

        total_loss += loss
        total_acc += acc
        num_batches += 1

    return total_loss / num_batches, total_acc / num_batches


def train_epoch(model, X_train, Y_train, y_train, criterion, optimizer, batch_size=32):
    indices = np.arange(len(X_train))
    np.random.shuffle(indices)

    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    for start in range(0, len(X_train), batch_size):
        batch_indices = indices[start:start + batch_size]

        X_batch = X_train[batch_indices]
        Y_batch = Y_train[batch_indices]
        y_batch = y_train[batch_indices]

        logits = model.forward(X_batch)
        loss = criterion.forward(logits, Y_batch)
        acc = compute_model_accuracy(logits, y_batch)

        grad = criterion.backward()
        model.backward(grad)
        optimizer.step()

        total_loss += loss
        total_acc += acc
        num_batches += 1

    return total_loss / num_batches, total_acc / num_batches


def fit(model, X_train, Y_train, y_train, X_test, Y_test, y_test,
        criterion, optimizer, epochs=20, batch_size=32):
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(
            model, X_train, Y_train, y_train, criterion, optimizer, batch_size
        )

        test_loss, test_acc = evaluate(
            model, X_test, Y_test, y_test, criterion, batch_size
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(
            f"epoch {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f}"
        )

    return history


def count_model_parameters(model):
    return sum(param.size for param in model.params())


def count_learnable_layers(model):
    count = 0

    def walk(layer):
        nonlocal count
        if isinstance(layer, (Dense, RBFDense)):
            count += 1
        elif isinstance(layer, Residual):
            walk(layer.layer)
        elif isinstance(layer, Sequential):
            for inner_layer in layer.layers:
                walk(inner_layer)

    walk(model)
    return count


input_dim = X_train.shape[1]
num_classes = Y_train.shape[1]


def wrap_block(block, previous_dim, hidden_dim, use_residual):
    return Residual(block) if use_residual and previous_dim == hidden_dim else block


def build_dense_model(hidden_dim=32, depth=1, use_residual=False):
    layers = []
    previous_dim = input_dim

    for _ in range(depth):
        layer = Sequential([Dense(previous_dim, hidden_dim), ReLU()])
        layers.append(wrap_block(layer, previous_dim, hidden_dim, use_residual))
        previous_dim = hidden_dim

    layers.append(Dense(previous_dim, num_classes))
    return Sequential(layers)


def build_rbf_model(hidden_dim=32, depth=1, use_residual=False, gamma=1.0):
    layers = []
    previous_dim = input_dim

    for _ in range(depth):
        layer = Sequential([RBFDense(previous_dim, hidden_dim, gamma=gamma), ReLU()])
        layers.append(wrap_block(layer, previous_dim, hidden_dim, use_residual))
        previous_dim = hidden_dim

    layers.append(Dense(previous_dim, num_classes))
    return Sequential(layers)


def build_mixed_model(hidden_dim=32, depth=2, use_residual=False, gamma=1.0):
    layers = []
    previous_dim = input_dim

    for layer_index in range(depth):
        if layer_index % 2 == 0:
            layer = Sequential([Dense(previous_dim, hidden_dim), ReLU()])
        else:
            layer = Sequential([RBFDense(previous_dim, hidden_dim, gamma=gamma), ReLU()])
        layers.append(wrap_block(layer, previous_dim, hidden_dim, use_residual))
        previous_dim = hidden_dim

    layers.append(Dense(previous_dim, num_classes))
    return Sequential(layers)


def run_experiments(builder, name, depths=(1, 2, 3), epochs=20, gamma=None):
    results = []

    for depth in depths:
        for use_residual in [False, True]:
            label = f"d={depth}" + (" +res" if use_residual else "")
            print(f"\n{name} | {label}")

            if gamma is None:
                model = builder(depth=depth, use_residual=use_residual)
            else:
                model = builder(depth=depth, use_residual=use_residual, gamma=gamma)

            loss_criterion = SoftArgMaxCrossEntropy()
            update_optimizer = Adam(model.params_and_grads(), lr=0.001)

            history = fit(
                model,
                X_train, Y_train, y_train,
                X_test, Y_test, y_test,
                loss_criterion, update_optimizer,
                epochs=epochs,
                batch_size=32
            )

            results.append({
                "label": label,
                "depth": depth,
                "use_residual": use_residual,
                "test_acc": history["test_acc"][-1],
                "test_loss": history["test_loss"][-1],
                "num_parameters": count_model_parameters(model),
                "num_learnable_layers": count_learnable_layers(model),
                "history": history
            })

    return results


output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (14, 10),
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_all_results(all_results_dict):
    colors = {
        "Dense": "tab:blue",
        "RBF": "tab:orange",
        "Mixed": "tab:green",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("EEG Eye State — Model Comparison", fontsize=15, fontweight="bold")

    ax_epoch = axes[0, 0]
    ax_params = axes[0, 1]
    ax_layers = axes[1, 0]
    ax_table = axes[1, 1]

    ax_epoch.set_title("Accuracy vs Epoch")
    ax_epoch.set_xlabel("Epoch")
    ax_epoch.set_ylabel("Test Accuracy")

    ax_params.set_title("Accuracy vs Parameters")
    ax_params.set_xlabel("Number of Parameters")
    ax_params.set_ylabel("Test Accuracy")

    ax_layers.set_title("Accuracy vs Learnable Layers")
    ax_layers.set_xlabel("Number of Learnable Layers")
    ax_layers.set_ylabel("Test Accuracy")

    for model_name, results in all_results_dict.items():
        color = colors[model_name]

        for use_residual in [False, True]:
            subset = [r for r in results if r["use_residual"] == use_residual]
            if not subset:
                continue

            linestyle = "--" if use_residual else "-"
            marker = "s" if use_residual else "o"
            label = model_name + (" +Res" if use_residual else "")

            for r in subset:
                ax_epoch.plot(
                    r["history"]["test_acc"],
                    color=color,
                    linestyle=linestyle,
                    alpha=0.95
                )

                ax_params.scatter(
                    r["num_parameters"],
                    r["test_acc"],
                    color=color,
                    marker=marker,
                    s=70,
                    alpha=0.9
                )

                ax_layers.scatter(
                    r["num_learnable_layers"],
                    r["test_acc"],
                    color=color,
                    marker=marker,
                    s=70,
                    alpha=0.9
                )

            ax_epoch.plot([], [], color=color, linestyle=linestyle, label=label)
            ax_params.scatter([], [], color=color, marker=marker, s=70, label=label)
            ax_layers.scatter([], [], color=color, marker=marker, s=70, label=label)

    for ax in [ax_epoch, ax_params, ax_layers]:
        ax.legend(frameon=False)
        ax.margins(x=0.03, y=0.08)

    ax_table.set_title("Best Models Summary")
    ax_table.axis("off")

    best_rows = []
    for model_name, results in all_results_dict.items():
        for use_residual in [False, True]:
            subset = [r for r in results if r["use_residual"] == use_residual]
            if not subset:
                continue
            best = max(subset, key=lambda r: r["test_acc"])
            best_rows.append([
                model_name + (" +Res" if use_residual else ""),
                best["depth"],
                best["num_parameters"],
                f"{best['test_acc']:.4f}"
            ])

    col_labels = ["Model", "Depth", "Params", "Accuracy"]

    table = ax_table.table(
        cellText=best_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.15, 1.8)

    best_overall_idx = max(range(len(best_rows)), key=lambda i: float(best_rows[i][3]))

    for row_idx in range(len(best_rows) + 1):
        for col_idx in range(len(col_labels)):
            cell = table[row_idx, col_idx]

            if row_idx == 0:
                cell.set_facecolor("#eaeaea")
                cell.set_text_props(fontweight="bold")
            elif row_idx - 1 == best_overall_idx:
                cell.set_facecolor("#dff0d8")
            else:
                cell.set_facecolor("white")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "all_models_summary.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()


np.random.seed(42)

dense_results = run_experiments(build_dense_model, "Dense", depths=[1, 2, 3])
rbf_results = run_experiments(build_rbf_model, "RBF", depths=[1, 2, 3], gamma=1.0)
mixed_results = run_experiments(build_mixed_model, "Mixed", depths=[2, 4, 6], gamma=1.0)

plot_all_results({
    "Dense": dense_results,
    "RBF": rbf_results,
    "Mixed": mixed_results,
})
