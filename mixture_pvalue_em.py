#!/usr/bin/env python3
# mixture_pvalue_em_ab.py
import numpy as np
from scipy.special import logsumexp, betaln
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize

__all__ = ["PValueMixture"]

class PValueMixture:
    """
    四组分 p 值混合模型，备择为 Beta(a,b)，且截断成分使用 Beta CDF 归一化：
      1. U(0,1)
      2. U(0,alpha)
      3. Beta(a,b)
      4. TruncBeta(a,b; 0,alpha) = Beta(a,b) / F_{a,b}(alpha)

    改进要点（基于模拟的启发）：
      - 更稳健的初始化：MOM + 备择子集(MLE) 兜底；可选 Storey(pi0) 估计。
      - 数值裁剪：对 p 与 F(a,b;alpha) 做下界，避免 log(0) 与下溢。
      - 约束：a∈(eps, 1-eps), b∈(1+eps, b_max)，可选 enforce_order(b >= a + order_gap)。
      - 正则：鼓励 a<1、b>1 的形态（对强效应更稳），防止跑飞。
    """
    def __init__(self,
                 alpha_init=0.05,
                 a_init=0.4,
                 b_init=1.8,
                 max_iter=500,
                 tol=1e-6,
                 grid_alpha=np.linspace(0.005, 0.25, 80),
                 fix_alpha=False,
                 eps=1e-6,
                 b_max=15.0,  # 降低上界，防止b撞上界
                 n_starts=5,   # 增加多次初始化
                 random_state=None,
                 # 新增：稳定性/先验偏好
                 clip_eps=1e-12,
                 use_storey_pi0=True,
                 storey_lambda=0.5,
                 enforce_order=False,  # 暂时关闭顺序约束
                 order_gap=0.0,
                 lambda_reg=1e-4,  # 减小正则化强度
                 # 新增：Dirichlet先验防止成分消失
                 dirichlet_alpha=1.2):
        self.alpha = float(alpha_init)
        self.a = float(a_init)
        self.b = float(b_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.grid_alpha = np.asarray(grid_alpha, float)
        self.fix_alpha = bool(fix_alpha)
        self.eps = float(eps)
        self.b_max = float(b_max)
        self.n_starts = int(n_starts)
        self.rng = np.random.default_rng(random_state)

        self.clip_eps = float(clip_eps)
        self.use_storey_pi0 = bool(use_storey_pi0)
        self.storey_lambda = float(storey_lambda)
        self.enforce_order = bool(enforce_order)
        self.order_gap = float(order_gap)
        self.lambda_reg = float(lambda_reg)
        self.dirichlet_alpha = float(dirichlet_alpha)

    # ---------- log 密度，稳定数值 ----------
    def _log_densities(self, p, a, b, alpha):
        """
        返回 shape [n,4] 的 log 密度矩阵:
          log f1, log f2, log f3, log f4
        """
        # 防止极端 0/1
        pe = np.clip(p, self.clip_eps, 1.0 - self.clip_eps)

        # 1) U(0,1)
        logf1 = np.zeros_like(pe)

        # 2) U(0, alpha)
        logf2 = np.full_like(pe, -np.inf)
        mask2 = (pe <= alpha)
        if np.any(mask2):
            logf2[mask2] = -np.log(max(alpha, self.clip_eps))

        # 3) Beta(a,b)
        log_Beta_ab = betaln(a, b)
        logf3 = (a - 1.0) * np.log(pe) + (b - 1.0) * np.log1p(-pe) - log_Beta_ab

        # 4) TruncBeta(a,b; 0,alpha)
        logf4 = np.full_like(pe, -np.inf)
        F_ab_alpha = beta_dist.cdf(alpha, a, b)
        F_ab_alpha = max(float(F_ab_alpha), 1e-300)       # 下界避免 log(0)
        log_norm = np.log(F_ab_alpha)

        mask4 = (pe <= alpha)
        if np.any(mask4):
            logf4[mask4] = ((a - 1.0) * np.log(pe[mask4]) +
                            (b - 1.0) * np.log1p(-pe[mask4]) -
                            log_Beta_ab - log_norm)

        return np.column_stack([logf1, logf2, logf3, logf4])

    # ---------- 观测对数似然 ----------
    def _loglik(self, p, pi, a, b, alpha):
        logf = self._log_densities(p, a, b, alpha)
        log_mix = np.log(pi + 1e-300) + logf  # broadcast
        ll = float(np.sum(logsumexp(log_mix, axis=1)))

        # 正则项：鼓励 a<1, b>1（避免跑到反常区域）
        if self.lambda_reg > 0:
            reg = self.lambda_reg * (max(0.0, a - 1.0)**2 + max(0.0, 1.0 - b)**2)
            ll -= reg
        return ll

    # ---------- E 步 ----------
    def _posteriors(self, p, pi, a, b, alpha):
        logf = self._log_densities(p, a, b, alpha)
        log_w = np.log(pi + 1e-300) + logf
        log_w -= logsumexp(log_w, axis=1, keepdims=True)
        return np.exp(log_w)

    # ---------- M 步：更新 pi（带Dirichlet先验） ----------
    def _mstep_pi(self, w):
        # 带Dirichlet先验的M步更新，防止成分消失
        # π_j = (sum_i w_ij + α_j - 1) / (n + sum_k (α_k - 1))
        n_samples = w.shape[0]
        alpha_prior = np.full(4, self.dirichlet_alpha)
        numerator = w.sum(axis=0) + alpha_prior - 1.0
        denominator = n_samples + alpha_prior.sum() - 4.0
        pi_new = numerator / denominator
        # 确保非负且和为1
        pi_new = np.maximum(pi_new, 1e-6)
        pi_new = pi_new / pi_new.sum()
        return pi_new

    # ---------- M 步：更新 (a,b) ----------
    def _mstep_ab(self, p, w, a0, b0):
        """
        最大化 Q(a,b) = E_{Z|p,theta}[log f3 + log f4]（加正则）
        盒约束：
        a ∈ (eps, 1-eps),  b ∈ (1+eps, b_max)
        可选顺序约束：b >= a + order_gap
        """
        eps, b_max = self.eps, self.b_max
        alpha = self.alpha
        lam = self.lambda_reg
        enforce_order = self.enforce_order
        order_gap = self.order_gap

        def nll_ab(x):
            a, b = x
            # 盒约束
            if not (eps < a < 1.0 - eps and 1.0 + eps <= b < b_max):
                return np.inf
            # 相对大小约束（可选）
            if enforce_order and not (b >= a + order_gap):
                return np.inf

            logf = self._log_densities(p, a, b, alpha)
            # 支持内的 mask
            mask2 = (p <= alpha)      # U(0,alpha) / TruncBeta 的支持
            # 只对"支持内"的元素计入期望，并确保数值稳定性
            val = 0.0
            # val += np.sum(w[:, 0] * logf[:, 0])                 # U(0,1) 分量，logf[:,0]是0，可省略
            if np.any(mask2):
                # 只对支持集内的点计算，避免 0 * (-inf)
                w1_safe = w[mask2, 1]
                logf1_safe = logf[mask2, 1]
                # 过滤掉 logf 为 -inf 的点
                finite_mask = np.isfinite(logf1_safe)
                if np.any(finite_mask):
                    val += np.sum(w1_safe[finite_mask] * logf1_safe[finite_mask])
            
            val += np.sum(w[:, 2] * logf[:, 2])                 # Beta(a,b) 支持为(0,1)，无 -inf
            
            if np.any(mask2):
                # 只对支持集内的点计算，避免 0 * (-inf)
                w3_safe = w[mask2, 3]
                logf3_safe = logf[mask2, 3]
                # 过滤掉 logf 为 -inf 的点
                finite_mask = np.isfinite(logf3_safe)
                if np.any(finite_mask):
                    val += np.sum(w3_safe[finite_mask] * logf3_safe[finite_mask])

            # 与 _loglik 中一致的正则（负号：最小化）
            if lam > 0:
                reg = lam * (max(0.0, a - 1.0)**2 + max(0.0, 1.0 - b)**2)
                val -= reg
            return -float(val)

        x0 = np.array([a0, b0], dtype=float)
        bounds = [(eps + 1e-12, 1.0 - eps - 1e-12),
                  (1.0 + eps + 1e-12, b_max - 1e-12)]
        res = minimize(nll_ab, x0, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=300, ftol=1e-9))
        if not res.success:
            # 失败回退并做轻微扰动
            a_hat = float(np.clip(a0, eps + 1e-12, 1.0 - eps - 1e-12))
            b_hat = float(np.clip(b0, 1.0 + eps + 1e-12, b_max - 1e-12))
            if enforce_order and b_hat < a_hat + order_gap:
                b_hat = min(b_max - 1e-12, a_hat + order_gap + 1e-3)
            return a_hat, b_hat
        a_hat, b_hat = map(float, res.x)

        # 最终投影一次，确保约束
        a_hat = float(np.clip(a_hat, eps + 1e-12, 1.0 - eps - 1e-12))
        b_hat = float(np.clip(b_hat, 1.0 + eps + 1e-12, b_max - 1e-12))
        if enforce_order and b_hat < a_hat + order_gap:
            b_hat = min(b_max - 1e-12, a_hat + order_gap + 1e-3)
        return a_hat, b_hat

    # ---------- M 步：更新 alpha ----------
    def _mstep_alpha(self, p, w, a, b):
        if self.fix_alpha:
            return self.alpha

        best_ll, best_alpha = -np.inf, self.alpha
        # 额外加自适应候选：小 p 的上分位点、经验 0.1、以及当前 alpha
        small_p = np.quantile(p, [0.90, 0.95, 0.99])
        cand_alpha = np.unique(np.clip(
            np.concatenate([self.grid_alpha, small_p, [0.1, self.alpha]]),
            self.clip_eps, 0.99))
        for cand in cand_alpha:
            logf = self._log_densities(p, a, b, cand)
            mask2 = (p <= cand)
            ll  = 0.0  # U(0,1) 分量，logf[:,0]是0，可省略
            
            if np.any(mask2):
                # 只对支持集内的点计算，避免 0 * (-inf)
                w1_safe = w[mask2, 1]
                logf1_safe = logf[mask2, 1]
                finite_mask = np.isfinite(logf1_safe)
                if np.any(finite_mask):
                    ll += np.sum(w1_safe[finite_mask] * logf1_safe[finite_mask])
            
            ll += np.sum(w[:,2] * logf[:,2])
            
            if np.any(mask2):
                # 只对支持集内的点计算，避免 0 * (-inf)
                w3_safe = w[mask2, 3]
                logf3_safe = logf[mask2, 3]
                finite_mask = np.isfinite(logf3_safe)
                if np.any(finite_mask):
                    ll += np.sum(w3_safe[finite_mask] * logf3_safe[finite_mask])
            
            if ll > best_ll:
                best_ll, best_alpha = ll, cand
        return float(best_alpha)

    # ---------- 初始化 ----------
    def _smart_init(self, p):
        # p 裁剪以稳健计算
        pe = np.clip(p, self.clip_eps, 1.0 - self.clip_eps)

        # (1) 初始混合权重：可选 Storey(pi0)
        if self.use_storey_pi0:
            lam = self.storey_lambda
            pi0_hat = min(1.0, np.mean(pe > lam) / (1.0 - lam + 1e-12))
            # 把“真无偏”(U01) 先放大到 pi0_hat，剩余均分给其它三类
            rest = max(0.0, 1.0 - pi0_hat)
            pi = np.array([pi0_hat, rest/3, rest/3, rest/3], dtype=float)
        else:
            pi = np.full(4, 0.25, dtype=float)

        # (2) a,b 初值：
        #   先尝试用 p<=alpha 的子集做 MLE（更贴近备择），失败则用 MOM 兜底。
        alpha0 = float(self.alpha)
        mask_alt = (pe <= max(alpha0, 5e-3))
        a0, b0 = self.a, self.b
        ok = False
        if np.any(mask_alt) and np.sum(mask_alt) >= 30:
            try:
                a_mle, b_mle, _, _ = beta_dist.fit(pe[mask_alt], floc=0, fscale=1)
                a0, b0 = float(a_mle), float(b_mle)
                ok = True
            except Exception:
                ok = False
        if not ok:
            # MOM（全体 p），再截断到盒约束
            m = float(np.mean(pe))
            v = float(np.var(pe, ddof=1))
            v_eff = max(v, 1e-12)
            t = m * (1 - m) / v_eff - 1
            a0 = m * t
            b0 = (1 - m) * t

        # 投影 + 轻扰动
        a0 = float(np.clip(a0, self.eps + 1e-6, 1.0 - self.eps - 1e-6))
        b0 = float(np.clip(b0, 1.0 + self.eps + 1e-6, self.b_max - 1e-6))
        if self.enforce_order and b0 < a0 + self.order_gap:
            b0 = min(self.b_max - 1e-6, a0 + self.order_gap + 1e-3)

        return pi, a0, b0

    # ---------- 主训练 ----------
    def fit(self, p):
        p = np.asarray(p, dtype=float)
        # 要求落在开区间
        if np.any((p <= 0) | (p >= 1)):
            raise ValueError("所有 p 值必须在 (0,1) 内部")
        # 保险起见，把 p 值在入口裁剪到开区间，避免 log(0)
        p = np.clip(p, self.clip_eps, 1.0 - self.clip_eps)

        best = None
        for s in range(self.n_starts):
            # 初始化（多起点：对 a,b 做微扰）
            pi, a, b = self._smart_init(p)
            if s > 0:
                a = float(np.clip(a * self.rng.lognormal(mean=0, sigma=0.1),
                                  self.eps + 1e-6, 1.0 - self.eps - 1e-6))
                b = float(np.clip(b * self.rng.lognormal(mean=0, sigma=0.1),
                                  1.0 + self.eps + 1e-6, self.b_max - 1e-6))
                if self.enforce_order and b < a + self.order_gap:
                    b = min(self.b_max - 1e-6, a + self.order_gap + 1e-3)

            alpha = float(self.alpha)
            ll_old = -np.inf

            for it in range(self.max_iter):
                # E step
                w = self._posteriors(p, pi, a, b, alpha)

                # M step: pi
                pi = self._mstep_pi(w)

                # M step: a,b
                a, b = self._mstep_ab(p, w, a, b)

                # M step: alpha
                alpha = self._mstep_alpha(p, w, a, b)

                # 监控对数似然（含正则）
                ll_new = self._loglik(p, pi, a, b, alpha)
                if abs(ll_new - ll_old) < self.tol:
                    break
                # 若偶发下降，略微回退 alpha 网格并继续
                if ll_new < ll_old - 1e-8:
                    alpha = self._mstep_alpha(p, w, a, b)
                ll_old = ll_new

            if best is None or ll_old > best["ll"]:
                best = dict(pi=pi.copy(), a=a, b=b, alpha=alpha, ll=ll_old)

        # 固化
        self.pi_ = best["pi"]
        self.a = best["a"]
        self.b = best["b"]
        self.alpha = best["alpha"]
        self.loglik_ = best["ll"]
        self.posteriors_ = self._posteriors(p, self.pi_, self.a, self.b, self.alpha)
        return self

    # ---------- API ----------
    def score(self, p):
        p = np.asarray(p, dtype=float)
        return self._loglik(p, self.pi_, self.a, self.b, self.alpha)

    def predict_proba(self, p=None):
        if p is None:
            return self.posteriors_
        p = np.asarray(p, dtype=float)
        return self._posteriors(p, self.pi_, self.a, self.b, self.alpha)

    def predict_labels(self, p=None):
        return self.predict_proba(p).argmax(axis=1)

    def print_summary(self):
        print("----- Mixture-of-p (Beta(a,b)) EM 结果 -----")
        print(f"alpha = {self.alpha:.6f}")
        print(f"a     = {self.a:.6f}")
        print(f"b     = {self.b:.6f}")
        for j,(pi,name) in enumerate(zip(self.pi_,
            ["U(0,1) (真,无偏)",
             "U(0,α) (真,偏)",
             "Beta(a,b) (假,无偏)",
             "TruncBeta (假,偏)"])):
            print(f"π{j+1} = {pi:7.4f}   {name}")
        print(f"loglik = {self.loglik_:.3f}")
        print("-------------------------------------------")
