import numpy as np


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X_cat, y, n_values, X_num=None):
        y = np.asarray(y)
        self.K = int(y.max()) + 1
        n = len(y)
        self.n_values_ = list(n_values)
        self.class_count_ = np.bincount(y, minlength=self.K).astype(float)
        with np.errstate(divide="ignore"):
            self.log_prior_ = np.log(self.class_count_ / n)

        self.count_, self.lik_, self.log_lik_ = [], [], []
        for j, V in enumerate(self.n_values_):
            cnt = np.zeros((self.K, V))
            for k in range(self.K):
                cnt[k] = np.bincount(X_cat[y == k, j], minlength=V)
            lik = (cnt + self.alpha) / (self.class_count_[:, None] + self.alpha * V)
            self.count_.append(cnt)
            self.lik_.append(lik)
            with np.errstate(divide="ignore"):
                self.log_lik_.append(np.log(lik))

        self.use_gauss_ = X_num is not None
        if self.use_gauss_:
            self.g_mean_ = np.stack([X_num[y == k].mean(axis=0) for k in range(self.K)])
            self.g_var_ = np.stack([X_num[y == k].var(axis=0) for k in range(self.K)]) + 1e-9
        return self

    def joint_log_proba(self, X_cat, X_num=None):
        """log P(c) + Σ log P(x_j | c)  -> ma trận [n, K]."""
        out = np.tile(self.log_prior_, (len(X_cat), 1))
        for j in range(len(self.n_values_)):
            out += self.log_lik_[j][:, X_cat[:, j]].T
        if self.use_gauss_:
            for k in range(self.K):
                out[:, k] += (-0.5 * np.log(2 * np.pi * self.g_var_[k])
                              - (X_num - self.g_mean_[k]) ** 2 / (2 * self.g_var_[k])).sum(axis=1)
        return out

    def n_undetermined(self, X_cat, X_num=None):
        """Số mẫu mà MỌI lớp đều có xác suất 0 (chỉ xảy ra khi α = 0)."""
        lj = self.joint_log_proba(X_cat, X_num)
        return int((~np.isfinite(lj).any(axis=1)).sum())

    def predict_proba(self, X_cat, X_num=None):
        lj = self.joint_log_proba(X_cat, X_num)
        stuck = ~np.isfinite(lj).any(axis=1)            # mọi lớp = 0 -> không có căn cứ, chia đều
        lj = np.where(stuck[:, None], 0.0, lj)
        lj = lj - lj.max(axis=1, keepdims=True)
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X_cat, X_num=None, threshold=0.5):
        return (self.predict_proba(X_cat, X_num)[:, 1] >= threshold).astype(int)

    def log_likelihood_ratio(self):
        """ln [P(x_j = v | lớp 1) / P(x_j = v | lớp 0)] cho từng đặc trưng, từng giá trị.
        > 0: giá trị đó nghiêng về lớp 1 (có bệnh); < 0: nghiêng về lớp 0. (chỉ cho bài toán 2 lớp)"""
        return [self.log_lik_[j][1] - self.log_lik_[j][0] for j in range(len(self.n_values_))]
