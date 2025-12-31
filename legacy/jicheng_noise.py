import itertools
import numpy as np
from collections import Counter
import scipy.linalg
import random
import time
from netsquid.nodes import Node, Network
from netsquid.components import QuantumChannel, ClassicalChannel
from netsquid.components.models.qerrormodels import FibreLossModel, DepolarNoiseModel
from netsquid.qubits import qubitapi as qapi, ketstates as ks, operators as ops
from itertools import product

def all_pauli_strings(n):
    return list(product(['I','X','Y','Z'], repeat=n))

def pauli_op_from_string(pstr):
    # pstr 是像 ('X','I','Z') 这样的 tuple
    return kron_all([PAULI[ch] for ch in pstr])

def eigen_product(bits, pstr):
    """给定一次多比特测量的 bitstring（如 (0,1,0)）和某个Pauli串pstr（含I），
    只在非I的位置把 bit 映为 ±1 后相乘；I 位置当作 1。"""
    res = 1.0
    for b, ch in zip(bits, pstr):
        if ch != 'I':
            res *= bit_to_eigenvalue(b)
    return res

# ======= 工具函数 =======
PAULI = {
    'I': np.array([[1, 0], [0, 1]], dtype=complex),
    'X': np.array([[0, 1], [1, 0]], dtype=complex),
    'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'Z': np.array([[1, 0], [0, -1]], dtype=complex)
}

def _normalize(weights_dict, eps=1e-12):
    total = sum(max(w, 0.0) for w in weights_dict.values()) + eps
    return {k: max(w, 0.0)/total for k, w in weights_dict.items()}

def _allocate_counts(weights, batch_size):
    """按权重分配整数 shots（最大余数法），返回 {setting: count}"""
    w = _normalize(weights)
    # 先按 floor 分配
    alloc = {k: int(batch_size * p) for k, p in w.items()}
    used = sum(alloc.values())
    # 剩余用小数部分最大的补齐
    remainders = sorted(
        [(k, (batch_size * w[k]) - alloc[k]) for k in w.keys()],
        key=lambda x: x[1], reverse=True
    )
    for i in range(batch_size - used):
        alloc[remainders[i][0]] += 1
    # 去掉分到 0 的（避免空循环）
    return {k: c for k, c in alloc.items() if c > 0}


def kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out

def bit_to_eigenvalue(bit):
    return +1 if bit == 0 else -1

def fidelity(rho, sigma):
    sqrt_rho = scipy.linalg.sqrtm(rho)
    return np.real(np.trace(scipy.linalg.sqrtm(sqrt_rho @ sigma @ sqrt_rho)))**2

# ======= QST 核心类 =======
class QSTExperiment:
    def __init__(self, n_qubits, prep_fn):
        self.n = n_qubits
        self.prep_fn = prep_fn
        self.settings = list(itertools.product(['X','Y','Z'], repeat=n_qubits))
        self.counts = {s: Counter() for s in self.settings}
        self.shots = {s: 0 for s in self.settings}

    def _projectors_for_setting(self, setting):
        # 返回单比特本征投影 [(P0,P1), ...]
        projs = []
        for axis in setting:
            evals, evecs = np.linalg.eigh(PAULI[axis])
            P0 = np.outer(evecs[:,0], np.conj(evecs[:,0]))
            P1 = np.outer(evecs[:,1], np.conj(evecs[:,1]))
            projs.append((P0, P1))
        return projs

    def _reconstruct_linear(self):
        d = 2 ** self.n
        rho = np.zeros((d, d), dtype=complex)

        # 遍历所有含 I 的 Pauli 串（除了全I，因为它的期望恒为1）
        for pstr in all_pauli_strings(self.n):
            if all(ch == 'I' for ch in pstr):
                # 加上 I^{⊗n} 项
                rho += np.eye(d, dtype=complex)
                continue

            # 估计 ⟨P⟩：对所有“在非I位与 pstr 匹配”的 settings 聚合统计
            num = 0.0  # 加和 c * (±1)
            den = 0    # shots 总数
            for setting in self.settings:  # setting 只含 X/Y/Z
                # 非I位置要完全匹配
                ok = True
                for ch_p, ch_s in zip(pstr, setting):
                    if ch_p != 'I' and ch_p != ch_s:
                        ok = False
                        break
                if not ok:
                    continue

                shots_s = self.shots[setting]
                if shots_s == 0:
                    continue
                den += shots_s
                # 累加本setting下的 ±1 加权计数
                for outcome_bits, c in self.counts[setting].items():
                    num += c * eigen_product(outcome_bits, pstr)

            exp_val = (num / den) if den > 0 else 0.0

            # 累计到 rho：rho += ⟨P⟩ * P
            rho += exp_val * pauli_op_from_string(pstr)

        # 归一化
        rho = rho / (2 ** self.n)
        # 投影到物理态（PSD + 迹1）
        vals, vecs = np.linalg.eigh(rho)
        vals = np.clip(vals, 0, None)
        s = vals.sum()
        if s == 0:
            rho = np.eye(d, dtype=complex) / d
        else:
            vals = vals / s
            rho = vecs @ np.diag(vals) @ vecs.conj().T
        return rho

    def _reconstruct_mle(self, max_iter=300, tol=1e-8, eps=1e-12):
        d = 2 ** self.n
        # 收集 POVM {E_k} 与频数 f_k
        Ek_list, fk_list = [], []
        N = 0
        for setting in self.settings:
            if self.shots[setting] == 0:
                continue
            projs = self._projectors_for_setting(setting)
            # 逐 bitstring 产生 E_k = ⊗ P_{bit}
            for bits, c in self.counts[setting].items():
                mats = [projs[i][bits[i]] for i in range(self.n)]
                Ek = kron_all(mats)
                Ek_list.append(Ek)
                fk_list.append(c)
                N += c
        if N == 0:
            return np.eye(d, dtype=complex)/d

        fk = np.array(fk_list, dtype=float) / N  # 归一化频率
        rho = np.eye(d, dtype=complex) / d       # 初始化

        for _ in range(max_iter):
            # 计算 p_k = Tr(Ek rho)
            pk = np.array([float(np.real(np.trace(E @ rho))) for E in Ek_list])
            pk = np.clip(pk, eps, None)
            # R = Σ (f_k/p_k) E_k
            R = np.zeros_like(rho, dtype=complex)
            for w, E in zip(fk/pk, Ek_list):
                R += w * E
            # 迭代更新：rho' = R rho R / Tr(R rho R)
            rho_new = R @ rho @ R
            tr = np.real(np.trace(rho_new))
            if tr <= eps:
                rho_new = np.eye(d, dtype=complex)/d
            else:
                rho_new = rho_new / tr
            # 收敛判据
            if np.linalg.norm(rho_new - rho, ord='fro') < tol:
                rho = rho_new
                break
            rho = rho_new
        return rho


    def measure_once(self, setting):
        qubits = self.prep_fn()
        results = []
        for qb, axis in zip(qubits, setting):
            obs = {'X': ops.X, 'Y': ops.Y, 'Z': ops.Z}[axis]
            m, _ = qapi.measure(qb, observable=obs, discard=True)
            results.append(m)
        return tuple(results)

    def add_shots(self, setting, n_shots):
        for _ in range(n_shots):
            outcome = self.measure_once(setting)
            self.counts[setting][outcome] += 1
            self.shots[setting] += 1

    def reconstruct_rho(self, method='linear', **kwargs):
        if method == 'linear':
            # ← 这里保留你现在“完整 Pauli 聚合”的实现
            return self._reconstruct_linear()
        elif method == 'mle':
            return self._reconstruct_mle(
                max_iter=kwargs.get('mle_max_iter', 300),
                tol=kwargs.get('mle_tol', 1e-8)
            )
        else:
            raise ValueError("Unknown method")



# ======= 策略函数 =======
def uniform_strategy(exp, rho_est, batch_size=5, **kwargs):
    """
    均匀策略（权重版）：对所有设置给相同权重，由 run_qst 按权重把本轮 batch_size 均摊。
    也可以改成“轮询返回单个 setting”的旧行为：直接 return exp.settings[idx]
    """
    w = 1.0 / len(exp.settings)
    return {s: w for s in exp.settings}


def random_strategy(exp, rho_est, batch_size=5, **kwargs):
    """
    随机策略：本轮把全部 batch_size 打到随机挑的一个设置上。
    返回 dict 形式，run_qst 会按权重分配（等价于全给这一项）。
    """
    s = random.choice(exp.settings)
    return {s: 1.0}


def variance_max_strategy(exp, rho_est, batch_size=5, epsilon=0.1):
    """
    用当前 ρ_est 估计 p=(1+<P>)/2 的方差 p(1-p) 作为不确定度；
    再乘覆盖惩罚并做 ε-混合，返回权重分配。
    """
    total = max(1, sum(exp.shots.values()))
    rounds = max(1, total // max(batch_size,1))
    # 退火：探索从 0.2 降到 0.02
    eps0, eps_min = 0.2, 0.02
    epsilon = max(eps_min, eps0 / np.sqrt(rounds))
    
    weights = {}
    uni = 1.0 / len(exp.settings)
    for setting in exp.settings:
        P = pauli_op_from_string(setting)
        exp_val = float(np.real(np.trace(P @ rho_est)))
        p = (1.0 + exp_val) / 2.0
        var = p * (1 - p)  # 二值变量方差（与“1-|exp_val|”等价到常数）
        cover = 1.0 / np.sqrt(1.0 + exp.shots[setting])
        weights[setting] = var * cover
    w = _normalize(weights)
    mixed = {s: (1 - epsilon) * w[s] + epsilon * uni for s in exp.settings}
    return mixed


def info_gain_strategy(exp, rho_est, batch_size=5, epsilon=0.1, temperature=0.35):
    """
    信息增益（香农熵）→ 权重；加 epsilon-探索与覆盖惩罚：
      weight ∝ softmax( H(setting) / T ) * (1 / sqrt(1 + shots_s))
      最后与均匀分布做 (1-ε, ε) 混合，避免陷入局部。
    返回: {setting: weight}
    """
    total = max(1, sum(exp.shots.values()))
    rounds = max(1, total // max(batch_size,1))
    # 退火：探索从 0.2 降到 0.02
    eps0, eps_min = 0.2, 0.02
    epsilon = max(eps_min, eps0 / np.sqrt(rounds))
    # InfoGain 的温度：从 0.6 降到 0.25（只在 info_gain_strategy 里用）
    if 'temperature' in locals():
        T0, T_min = 0.6, 0.25
        temperature = max(T_min, T0 / np.sqrt(rounds))

    weights = {}
    uni = 1.0 / len(exp.settings)
    for setting in exp.settings:
        P = pauli_op_from_string(setting)
        exp_val = float(np.real(np.trace(P @ rho_est)))
        p_plus = (1.0 + exp_val) / 2.0
        p_minus = 1.0 - p_plus
        # 二元熵
        eps = 1e-12
        H = 0.0
        if p_plus > eps:
            H -= p_plus * np.log2(p_plus)
        if p_minus > eps:
            H -= p_minus * np.log2(p_minus)
        # 覆盖惩罚：测得越多，权重越小
        cover = 1.0 / np.sqrt(1.0 + exp.shots[setting])
        weights[setting] = np.exp(H / max(temperature,1e-6)) * cover

    # 归一化后做 ε-混合
    w = _normalize(weights)
    mixed = {s: (1 - epsilon) * w[s] + epsilon * uni for s in exp.settings}
    return mixed  # 让 run_qst 按权重分配


def two_stage_strategy(exp, rho_est, batch_size=5, **kwargs):
    """
    两阶段：前期均匀探索，后期用“方差权重”自适应。
    统一为“返回权重字典”的接口，便于 run_qst 按 batch_size 拆分。
    """
    total = sum(exp.shots.values())
    if total < len(exp.settings) * 5:
        # 前期：均匀探索
        w = 1.0 / len(exp.settings)
        return {s: w for s in exp.settings}
    else:
        # 后期：调用方差权重策略（已支持返回权重dict）
        return variance_max_strategy(exp, rho_est, batch_size=batch_size)

def bayesian_strategy(exp, rho_est, batch_size=5, epsilon=0.1):
    """
    Beta(1,1) 后验的方差 Var[p] 作为不确定度权重：
      每个 setting 下，把全部 bitstring 归并为 ±1 两类，再算 posterior var。
      weight ∝ Var[p] * (1 / sqrt(1 + shots_s))
      最后与均匀分布做 ε-混合。
    返回: {setting: weight}
    """
    total = max(1, sum(exp.shots.values()))
    rounds = max(1, total // max(batch_size,1))
    # 退火：探索从 0.2 降到 0.02
    eps0, eps_min = 0.2, 0.02
    epsilon = max(eps_min, eps0 / np.sqrt(rounds))
    
    weights = {}
    uni = 1.0 / len(exp.settings)
    for setting in exp.settings:
        shots_s = exp.shots[setting]
        n_plus = 0
        for outcome_bits, c in exp.counts[setting].items():
            eig = 1
            for b in outcome_bits:
                eig *= bit_to_eigenvalue(b)
            if eig == +1:
                n_plus += c
        n_minus = shots_s - n_plus
        alpha = 1 + n_plus
        beta_ = 1 + n_minus
        var_p = (alpha * beta_) / (((alpha + beta_) ** 2) * (alpha + beta_ + 1))
        cover = 1.0 / np.sqrt(1.0 + shots_s)
        weights[setting] = var_p * cover

    w = _normalize(weights)
    mixed = {s: (1 - epsilon) * w[s] + epsilon * uni for s in exp.settings}
    return mixed


# ========= PATCH A: enhanced run_qst with history / early stop =========
def run_qst(prep_fn, rho_true, strategy_fn, n_qubits=1,
            total_shots=500, init_shots=2, batch_size=5, recon='linear',
            rho_ref=None, F_star_target=None,
            track_history=False,
            early_stop=None,  # e.g. {'delta': 0.02, 'patience': 2}
            strategy_name=None, scenario_name=None, seed=None):
    """
    Returns:
      rho_final, F_est_target, history(list of dict), alloc_summary(dict)
    history (if enabled): list of records after each batch:
       {'shots': M, 'F_est_target':..., 'gap_theory':..., 'F_est_true':..., 'time_s': ...}
    alloc_summary: {setting: count}
    """
    t0 = time.time()
    exp = QSTExperiment(n_qubits, prep_fn)
    # 初始化覆盖
    for setting in exp.settings:
        exp.add_shots(setting, init_shots)

    history = []
    patience_cnt = 0
    # 可选：初始化后也记录一个点
    if track_history:
        rho0 = exp.reconstruct_rho(method=recon)
        F_et0 = fidelity(rho0, rho_true)
        gap0 = abs(F_et0 - (F_star_target if F_star_target is not None else F_et0))
        F_er0 = fidelity(rho0, rho_ref) if rho_ref is not None else float('nan')
        history.append({'shots': sum(exp.shots.values()),
                        'F_est_target': F_et0,
                        'gap_theory': gap0,
                        'F_est_true': F_er0,
                        'time_s': time.time() - t0})

    while sum(exp.shots.values()) < total_shots:
        # 用当前估计挑选下一批
        rho_est = exp.reconstruct_rho(method=recon)
        suggestion = strategy_fn(exp, rho_est, batch_size=batch_size)

        # 执行一次批量分配
        if isinstance(suggestion, dict):
            alloc = _allocate_counts(suggestion, batch_size)
            for setting, cnt in alloc.items():
                exp.add_shots(setting, cnt)
        else:
            exp.add_shots(suggestion, batch_size)

        # 记录当前性能
        rho_cur = exp.reconstruct_rho(method=recon)
        F_est_target = fidelity(rho_cur, rho_true)
        if F_star_target is not None:
            gap = abs(F_est_target - F_star_target)
        else:
            gap = float('nan')
        F_est_true = fidelity(rho_cur, rho_ref) if rho_ref is not None else float('nan')

        if track_history:
            history.append({'shots': sum(exp.shots.values()),
                            'F_est_target': F_est_target,
                            'gap_theory': gap,
                            'F_est_true': F_est_true,
                            'time_s': time.time() - t0})

        # 早停
        if early_stop and (not np.isnan(gap)):
            if gap <= early_stop.get('delta', 0.02):
                patience_cnt += 1
                if patience_cnt >= early_stop.get('patience', 2):
                    break
            else:
                patience_cnt = 0

    rho_final = exp.reconstruct_rho(method=recon)
    F_final = fidelity(rho_final, rho_true)
    # 分配直方图
    alloc_summary = { ''.join(setting): exp.shots[setting] for setting in exp.settings }

    return rho_final, F_final, history, alloc_summary
# ======================= END PATCH A =======================



# ======= 新增：获取参考真态 =======
def get_reference_state(prep_fn, n_qubits, rho_target, ref_shots=100000):
    """用大量shots均匀测量，近似无统计误差的真实态"""
    exp_ref = QSTExperiment(n_qubits, prep_fn)
    for setting in exp_ref.settings:
        exp_ref.add_shots(setting, ref_shots // len(exp_ref.settings))
    rho_star = exp_ref.reconstruct_rho()  # 近似真态
    F_star_target = fidelity(rho_star, rho_target)  # 理论保真度
    return rho_star, F_star_target

# ======= 场景函数（加入可调噪声）=======

def scenario_single_node(depol_rate=0.0):
    """单节点本地测量：可选单比特退极化噪声。"""
    def prep():
        [q] = qapi.create_qubits(1)
        qapi.assign_qstate([q], ks.s0)
        qapi.operate(q, ops.H)   # 理想目标是 |+>
        if depol_rate > 0:
            depol = DepolarNoiseModel(depolar_rate=depol_rate, time_independent=True)
            depol.error_operation([q])
        return [q]

    # 目标态仍然是理想 |+>，噪声视为网络/物理层的性能
    rho_true = np.array([[0.5, 0.5],
                         [0.5, 0.5]], dtype=complex)
    return prep, rho_true


def scenario_two_nodes(depol_rate=0.0):
    """两节点 Bell 纠缠：可选在两端加退极化噪声。"""
    def prep():
        qA, qB = qapi.create_qubits(2)
        qapi.assign_qstate([qA, qB], ks.b00)
        if depol_rate > 0:
            depol = DepolarNoiseModel(depolar_rate=depol_rate, time_independent=True)
            depol.error_operation([qA])
            depol.error_operation([qB])
        return [qA, qB]

    rho_true = np.array([[0.5, 0,   0,   0.5],
                         [0,   0,   0,   0  ],
                         [0,   0,   0,   0  ],
                         [0.5, 0,   0,   0.5]], dtype=complex)
    return prep, rho_true


def scenario_linear_chain(depol_rate=0.02):
    """多跳链：在链路两端加入退极化噪声（可调强度）。"""
    def prep():
        q1, q2 = qapi.create_qubits(2)
        qapi.assign_qstate([q1, q2], ks.b00)
        if depol_rate > 0:
            depol = DepolarNoiseModel(depolar_rate=depol_rate, time_independent=True)
            depol.error_operation([q1])
            depol.error_operation([q2])
        return [q1, q2]

    rho_true = np.array([[0.5, 0,   0,   0.5],
                         [0,   0,   0,   0  ],
                         [0,   0,   0,   0  ],
                         [0.5, 0,   0,   0.5]], dtype=complex)
    return prep, rho_true


def scenario_star_topology(loss_prob=0.02, depol_rate=0.0):
    """星型拓扑：中心 C 和边缘 A 纠缠，可调链路丢包和退极化。"""
    def prep():
        qC, qA = qapi.create_qubits(2)
        qapi.assign_qstate([qC, qA], ks.b00)

        # 链路丢包：用 |0> 填充
        if loss_prob > 0 and random.random() < loss_prob:
            qapi.assign_qstate([qA], ks.s0)

        # 可选退极化
        if depol_rate > 0:
            depol = DepolarNoiseModel(depolar_rate=depol_rate, time_independent=True)
            depol.error_operation([qC])
            depol.error_operation([qA])

        return [qC, qA]

    rho_true = np.array([[0.5, 0,   0,   0.5],
                         [0,   0,   0,   0  ],
                         [0,   0,   0,   0  ],
                         [0.5, 0,   0,   0.5]], dtype=complex)
    return prep, rho_true


def scenario_full_mesh(depol_rate=0.05):
    """全连通小网：用简化的两端退极化来代表多路径噪声。"""
    def prep():
        q1, q2 = qapi.create_qubits(2)
        qapi.assign_qstate([q1, q2], ks.b00)
        if depol_rate > 0:
            depol = DepolarNoiseModel(depolar_rate=depol_rate, time_independent=True)
            depol.error_operation([q1])
            depol.error_operation([q2])
        return [q1, q2]

    rho_true = np.array([[0.5, 0,   0,   0.5],
                         [0,   0,   0,   0  ],
                         [0,   0,   0,   0  ],
                         [0.5, 0,   0,   0.5]], dtype=complex)
    return prep, rho_true

# ======= 主程序 =======
if __name__ == "__main__":
    strategies = {
        "Uniform": uniform_strategy,
        "Random": random_strategy,
        "VarianceMax": variance_max_strategy,
        "InfoGain": info_gain_strategy,
        "TwoStage": two_stage_strategy,
        "Bayesian": bayesian_strategy
    }

    scenarios = {
        "SingleNode": scenario_single_node,
        "TwoNodes": scenario_two_nodes,
        "LinearChain": scenario_linear_chain,
        "Star": scenario_star_topology,
        "FullMesh": scenario_full_mesh
    }

    for scen_name, scen_fn in scenarios.items():
        prep_fn, rho_true = scen_fn()
        n_qubits = len(rho_true).bit_length() - 1

        # 先离线获取参考真态和理论保真度
        rho_star, F_star_target = get_reference_state(prep_fn, n_qubits, rho_true)

        print(f"\n=== Scenario: {scen_name} ===")
        print(f"[Reference] F_star_target = {F_star_target:.6f}")
        if scen_name=='SingleNode':
            recon_value='linear'
        else:
            recon_value='mle'
        for strat_name, strat_fn in strategies.items():
            rho_est, F_est_target = run_qst(prep_fn, rho_true, strategy_fn=strat_fn, n_qubits=n_qubits, total_shots=800, init_shots=6, batch_size=16, recon=recon_value)
            #rho_est, F_est_target = run_qst(prep_fn, rho_true, strategy_fn=strat_fn, n_qubits=n_qubits, total_shots=100, init_shots=2, batch_size=5)
            
            # 对真态的保真度
            F_est_true = fidelity(rho_est, rho_star)
            # 与理论保真度的差
            diff_theory = abs(F_est_target - F_star_target)

            print(f"[{strat_name}] "
                  f"F_est_target={F_est_target:.4f} "
                  f"Diff_theory={diff_theory:.4f} "
                  f"F_est_true={F_est_true:.4f}")

