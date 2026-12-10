"""A small multilayer perceptron in PyTorch, wrapped as a scikit-learn classifier
so it can go inside Pipeline / GridSearchCV like the other models."""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)


class TorchMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden=(256, 64), dropout=0.3, weight_decay=1e-4, lr=1e-3,
                 max_epochs=200, patience=15, batch_size=64, class_weight="balanced", random_state=0):
        self.hidden, self.dropout, self.weight_decay, self.lr = hidden, dropout, weight_decay, lr
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.class_weight, self.random_state = class_weight, random_state

    def _build(self, n_in, n_out):
        layers, prev = [], n_in
        for h in self.hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout)]
            prev = h
        layers.append(torch.nn.Linear(prev, n_out))  # softmax is inside the cross-entropy loss
        return torch.nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        X = np.asarray(X, dtype=np.float32)
        # Hold out 10% of the training data for early stopping.
        Xtr, Xva, ytr, yva = train_test_split(X, y_idx, test_size=0.1, stratify=y_idx, random_state=self.random_state)
        Xtr, Xva = torch.tensor(Xtr), torch.tensor(Xva)
        ytr, yva = torch.tensor(ytr), torch.tensor(yva)
        weights = None
        if self.class_weight == "balanced":
            counts = np.bincount(y_idx, minlength=len(self.classes_))
            weights = torch.tensor(len(y_idx) / (len(self.classes_) * counts), dtype=torch.float32)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        self.model_ = self._build(X.shape[1], len(self.classes_))
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        g = torch.Generator().manual_seed(self.random_state)
        best, best_state, wait = np.inf, None, 0
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(Xtr), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss_fn(self.model_(Xtr[b]), ytr[b]).backward()
                opt.step()
            self.model_.eval()
            with torch.no_grad():
                val = loss_fn(self.model_(Xva), yva).item()
            if val < best - 1e-4:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.n_epochs_ = epoch + 1
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(torch.tensor(np.asarray(X, dtype=np.float32))), 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
