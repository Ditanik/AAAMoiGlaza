"""Персональная модель: признаки глаз/позы → точка экрана.

Две головы, обучается та, что точнее на валидации:
  ridge — линейная/квадратичная регрессия со стандартизацией (быстро, надёжно);
  mlp   — маленькая сеть 9→64→32→2 (ReLU, Adam, L2, early stopping) на numpy.

Обучение — секунды на CPU при тысячах сэмплов (датасет pursuit-сборщика
и/или dwell-метки из клавиатуры). Сохранение — JSON (веса списками).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PM_VERSION = 1
FEAT_DIM = 9


# =============================================================================
def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-9] = 1.0
    return mu, sigma


# =============================================================================
class _Ridge:
    """Ridge-регрессия со свободным членом, α по сетке на валидации."""

    GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

    def __init__(self) -> None:
        self.mu = np.zeros(FEAT_DIM)
        self.sigma = np.ones(FEAT_DIM)
        self.W = np.zeros((FEAT_DIM + 1, 2))

    def fit(self, X: np.ndarray, Y: np.ndarray,
            Xv: np.ndarray, Yv: np.ndarray) -> float:
        self.mu, self.sigma = _standardize_fit(X)
        Z = np.hstack([(X - self.mu) / self.sigma, np.ones((len(X), 1))])
        Zv = np.hstack([(Xv - self.mu) / self.sigma, np.ones((len(Xv), 1))])
        n = len(Z)
        reg = np.eye(FEAT_DIM + 1)
        reg[FEAT_DIM, FEAT_DIM] = 0.0  # свободный член не регуляризуем
        best_err, best_W = float("inf"), self.W
        for alpha in self.GRID:
            W = np.linalg.solve(Z.T @ Z + alpha * n * reg, Z.T @ Y)
            err = float(np.sqrt(np.mean(np.sum((Zv @ W - Yv) ** 2, axis=1))))
            if err < best_err:
                best_err, best_W = err, W
        self.W = best_W
        return best_err

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.hstack([(X - self.mu) / self.sigma, np.ones((len(X), 1))])
        return Z @ self.W

    # ---- сериализация ----
    def to_dict(self) -> dict:
        return {"mu": self.mu.tolist(), "sigma": self.sigma.tolist(),
                "W": self.W.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "_Ridge":
        m = cls()
        m.mu = np.asarray(d["mu"], dtype=np.float64)
        m.sigma = np.asarray(d["sigma"], dtype=np.float64)
        m.W = np.asarray(d["W"], dtype=np.float64)
        return m


# =============================================================================
class _MLP:
    """9→h1→h2→2, ReLU, Adam, L2, early stopping по валидации. Чистый numpy."""

    def __init__(self, h1: int = 64, h2: int = 32, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.h1, self.h2 = h1, h2
        self.W1 = rng.normal(0, 0.3, (FEAT_DIM, h1))
        self.b1 = np.zeros(h1)
        self.W2 = rng.normal(0, 0.3, (h1, h2))
        self.b2 = np.zeros(h2)
        self.W3 = rng.normal(0, 0.3, (h2, 2))
        self.b3 = np.zeros(2)
        self.mu = np.zeros(FEAT_DIM)
        self.sigma = np.ones(FEAT_DIM)
        # Adam-состояние
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------- forward
    def _forward(self, Z: np.ndarray):
        a1 = np.maximum(Z @ self.W1 + self.b1, 0.0)
        a2 = np.maximum(a1 @ self.W2 + self.b2, 0.0)
        out = a2 @ self.W3 + self.b3
        return Z, a1, a2, out

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, _, _, out = self._forward((X - self.mu) / self.sigma)
        return out

    # -------------------------------------------------------------- train
    def fit(self, X: np.ndarray, Y: np.ndarray, Xv: np.ndarray, Yv: np.ndarray,
            epochs: int = 500, batch: int = 64, lr: float = 2e-3,
            l2: float = 1e-4, patience: int = 40) -> float:
        self.mu, self.sigma = _standardize_fit(X)
        n = len(X)
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                  "W3": self.W3, "b3": self.b3}
        self._m = {k: np.zeros_like(p) for k, p in params.items()}
        self._v = {k: np.zeros_like(p) for k, p in params.items()}
        step = 0
        best_err, best_state, bad = float("inf"), None, 0
        rng = np.random.default_rng(0)
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                Zb, a1, a2, out = self._forward((X[b] - self.mu) / self.sigma)
                d_out = (out - Y[b]) / len(b)                       # (B,2)
                dW3 = a2.T @ d_out + l2 * self.W3
                db3 = d_out.sum(axis=0)
                d_a2 = d_out @ self.W3.T
                d_a2[a2 <= 0] = 0.0
                dW2 = a1.T @ d_a2 + l2 * self.W2
                db2 = d_a2.sum(axis=0)
                d_a1 = d_a2 @ self.W2.T
                d_a1[a1 <= 0] = 0.0
                dW1 = Zb.T @ d_a1 + l2 * self.W1
                db1 = d_a1.sum(axis=0)
                grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
                         "W3": dW3, "b3": db3}
                step += 1
                for k, g in grads.items():
                    self._m[k] = 0.9 * self._m[k] + 0.1 * g
                    self._v[k] = 0.999 * self._v[k] + 0.001 * g * g
                    mh = self._m[k] / (1 - 0.9 ** step)
                    vh = self._v[k] / (1 - 0.999 ** step)
                    params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            err = float(np.sqrt(np.mean(np.sum(
                (self.predict(Xv) - Yv) ** 2, axis=1))))
            if err < best_err - 1e-4:
                best_err, bad = err, 0
                best_state = {k: p.copy() for k, p in params.items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            for k, p in best_state.items():
                setattr(self, k, p)
        return best_err

    # ---- сериализация ----
    def to_dict(self) -> dict:
        return {"h1": self.h1, "h2": self.h2,
                "W1": self.W1.tolist(), "b1": self.b1.tolist(),
                "W2": self.W2.tolist(), "b2": self.b2.tolist(),
                "W3": self.W3.tolist(), "b3": self.b3.tolist(),
                "mu": self.mu.tolist(), "sigma": self.sigma.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "_MLP":
        m = cls(d.get("h1", 64), d.get("h2", 32))
        for k in ("W1", "b1", "W2", "b2", "W3", "b3", "mu", "sigma"):
            setattr(m, k, np.asarray(d[k], dtype=np.float64))
        return m


# =============================================================================
class PersonalGazeModel:
    """Персональная модель: выбирает ridge или MLP по валидации."""

    def __init__(self) -> None:
        self.kind = "none"
        self.ridge: _Ridge | None = None
        self.mlp: _MLP | None = None
        self.val_err_px: float = float("inf")
        self.n_train = 0
        self.n_val = 0

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, Y: np.ndarray, val_frac: float = 0.15,
            seed: int = 0) -> dict:
        if len(X) < 30:
            raise ValueError(f"слишком мало сэмплов: {len(X)} (нужно ≥30)")
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        n_val = max(10, int(len(X) * val_frac))
        vi, ti = idx[:n_val], idx[n_val:]
        Xv, Yv, Xt, Yt = X[vi], Y[vi], X[ti], Y[ti]

        r = _Ridge()
        r_err = r.fit(Xt, Yt, Xv, Yv)
        m = _MLP()
        m_err = m.fit(Xt, Yt, Xv, Yv)

        if r_err <= m_err:
            self.kind, self.ridge, self.mlp = "ridge", r, None
            self.val_err_px = r_err
        else:
            self.kind, self.ridge, self.mlp = "mlp", None, m
            self.val_err_px = m_err
        self.n_train, self.n_val = len(Xt), len(Xv)
        return {"kind": self.kind, "val_err_px": self.val_err_px,
                "ridge_err_px": r_err, "mlp_err_px": m_err,
                "n_train": self.n_train, "n_val": self.n_val}

    # ------------------------------------------------------------------
    def predict(self, feat: tuple[float, ...]) -> tuple[float, float]:
        X = np.asarray(feat, dtype=np.float64).reshape(1, -1)
        if self.kind == "ridge" and self.ridge is not None:
            x, y = self.ridge.predict(X)[0]
        elif self.kind == "mlp" and self.mlp is not None:
            x, y = self.mlp.predict(X)[0]
        else:
            raise ValueError("модель не обучена")
        return float(x), float(y)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        data = {
            "version": PM_VERSION,
            "kind": self.kind,
            "val_err_px": round(self.val_err_px, 1),
            "n_train": self.n_train,
            "n_val": self.n_val,
        }
        if self.ridge is not None:
            data["ridge"] = self.ridge.to_dict()
        if self.mlp is not None:
            data["mlp"] = self.mlp.to_dict()
        p = Path(path)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PersonalGazeModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls()
        m.kind = data.get("kind", "none")
        m.val_err_px = data.get("val_err_px", float("inf"))
        m.n_train = data.get("n_train", 0)
        m.n_val = data.get("n_val", 0)
        if "ridge" in data:
            m.ridge = _Ridge.from_dict(data["ridge"])
        if "mlp" in data:
            m.mlp = _MLP.from_dict(data["mlp"])
        return m
