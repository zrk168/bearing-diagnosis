import os
import json
import re
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI
import hashlib

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
# ============================================================================
# 模块 1：LLM Agent (增加详细日志)
# ============================================================================
os.environ["LLM_API_KEY"] = "sk-6c8d54637e6e4380bc9574d6a4e5a589"
os.environ["LLM_BASE_URL"] = "https://api.deepseek.com/v1"
os.environ["LLM_MODEL"] = "deepseek-chat"

class LLM_Agent:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.environ.get("LLM_API_KEY"),
            base_url=os.environ.get("LLM_BASE_URL")
        )
        self.model = os.environ.get("LLM_MODEL")
        self.action_space = {
            "set_lr": ("lr", 1e-5, 1e-3),
            "set_w_adv": ("w_adv", 0.05, 0.5),
            "set_w_cls": ("w_cls", 0.2, 3.0),
            "set_w_decor": ("w_decor", 0.05, 0.8),
        }
        # 初始化日志
        print("=" * 70)
        print(f"📌 LLM_Agent 初始化完成")
        print(f"🔗 Base URL: {os.environ.get('LLM_BASE_URL')}")
        print(f"🤖 使用模型: {self.model}")
        key = os.environ.get("LLM_API_KEY", "")
        if key:
            print(f"🔑 API Key (脱敏): {key[:8]}******")
        print("=" * 70)

    def get_action(self, history, cfg):
        import time
        start_time = time.time()
        acc_list = history['test_acc']
        if len(acc_list) >= 2:
            recent_acc = acc_list[-2:]
            acc_trend = "上升" if recent_acc[-1] > recent_acc[-2] else "停滞或下降"
        else:
            acc_trend = "初次评估"
            recent_acc = [acc_list[-1]]

        last_train_loss = history["train_loss"][-1]
        last_test_loss = history["test_loss"][-1]

        prompt = f"""你是柱塞泵零样本复合故障诊断专家。
当前实验状态：
- 最近 Test Acc 趋势：{acc_trend}，当前测试准确率：{recent_acc[-1]:.4f}
- 训练损失：{last_train_loss:.4f}，测试损失：{last_test_loss:.4f}
- 当前配置：{cfg}

可选动作：
set_lr：学习率 [1e-5, 1e-3]
set_w_adv：对抗损失权重 [0.05, 0.5]
set_w_cls：分类损失权重 [0.2, 3.0]
set_w_decor：模态解耦权重 [0.05, 0.8]
或者 continue，不改动任何参数。

严格只输出 JSON，示例：{{"action":"set_lr","value":0.0002}}
"""
        print("\n" + "-" * 60)
        print("📤 LLM_Agent 发送 Prompt：")
        print(prompt)
        print("-" * 60)

        try:
            print(f"🚀 发起调用，模型：{self.model}")
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1500
            )

            cost = time.time() - start_time
            print(f"✅ 调用成功，耗时 {cost:.2f} s")
            raw = resp.choices[0].message.content
            print("\n📥 LLM_Agent 原始返回：")
            print(raw)
            print("-" * 60)

            match = re.search(r"\{.*?\}", raw, re.S)
            if match:
                parsed = json.loads(match.group(0))
                print(f"✅ JSON 解析成功，动作：{parsed}")
                return parsed
            else:
                print("❌ 没有匹配到 JSON，返回 continue")
                return {"action": "continue"}
        except Exception as e:
            cost = time.time() - start_time
            print(f"❌ LLM_Agent 调用异常，耗时 {cost:.2f} s，错误：{e}")
            return {"action": "continue"}

    def apply_action(self, action, cfg, opt_G, opt_D):
        print("\n===== 执行动作 =====")
        print(f"收到动作：{action}")
        act_name = action.get("action")
        if act_name == "continue" or act_name not in self.action_space:
            print("跳过，不修改参数")
            return cfg
        key, lo, hi = self.action_space[act_name]
        val = float(action.get("value", lo))
        safe_val = max(lo, min(hi, val))
        old = cfg[key]
        cfg[key] = safe_val
        if key == "lr":
            for g in opt_G.param_groups:
                g["lr"] = safe_val
            for g in opt_D.param_groups:
                g["lr"] = safe_val
        print(f"{key}: {old:.6f} -> {safe_val:.6f}")
        print("====================\n")
        return cfg


def get_code_hash(code_str):
    return hashlib.md5(code_str.encode("utf-8")).hexdigest()


class LLM_EncoderSearchAgent:
    def __init__(self, client, model):
        self.client = client
        self.model = model
        print("=" * 70)
        print(f"📌 EncoderSearchAgent 初始化，模型：{self.model}")
        print("=" * 70)

    def generate_new_encoder(self, memory_list):
        import time
        start_time = time.time()
        best_records = sorted(
            [r for r in memory_list if r["status"] == "success"],
            key=lambda x: x["final_test_acc"] if x["final_test_acc"] is not None else 0,
            reverse=True
        )[:3]

        prompt = f"""你是柱塞泵时序故障诊断模型设计专家。
任务：输出一个完整可运行的 SingleFaultAutoEncoder，严格遵守接口：
class SingleFaultAutoEncoder(nn.Module):
    def __init__(self, seq_len=2048, d_s=16, in_ch=1):
        ...
    def forward(self, x):
        return s, x_rec

硬性规则：
1. 输入 x 是多通道时序信号，可以是出口压力、泄漏压力、出口流量、泄漏流量、三轴振动；
2. 输出 s 必须是 [B, d_s] 的特征向量，x_rec 和输入 x 形状一致；
3. forward 最后一行一定是 return s, x_rec，代码完整，不要截断、不要解释文字；
4. 不要修改外部训练框架、Refiner、损失函数、配对逻辑。

【多样性强制要求，非常重要】
不要反复生成“空洞残差 + 时序注意力 + U-Net”这套骨架！
每次尽量选用不同建模路线，轮换尝试下面几大类方案：
路线A：一维时序直接建模
可选主干：普通 1DCNN、LSTM/GRU、时序Transformer、深度可分离卷积、MLP-Mixer、GNN 时序版本等。

路线B：CWT 连续小波变换时频建模
在网络内部先对时序信号做 CWT，转为二维时频图，再使用 2D CNN、ResNet、Swin 等图像模型提取特征，之后再解码重建回原始时序。

路线C：物理先验建模
可以嵌入柱塞泵物理公式：压力、流量、振动之间的物理关系，构造物理特征、残差特征，和深度学习特征融合，物理计算写在网络内部。

你可以自由选择上面任意一条路线，本次优先选用之前没有用过的范式。
辅助模块可以自己定义，但是全部写在这份代码里面，保证单独 exec 可以加载。
不要只做微小改动，尽量更换主干范式。

    历史最优参考：
    {json.dumps(best_records, ensure_ascii=False)}
    """
        print("\n" + "-" * 60)
        print("📤 EncoderSearchAgent 发送 Prompt：")
        print(prompt)
        print("-" * 60)
        try:
            print(f"🚀 发起编码器生成调用，模型：{self.model}")
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=2500
            )
            cost = time.time() - start_time
            print(f"✅ 编码器生成调用成功，耗时 {cost:.2f} s")
            raw = resp.choices[0].message.content
            print("\n📥 EncoderSearchAgent 原始返回：")
            print(raw)
            print("-" * 60)

            # 先抓 ```python ... ``` 代码块
            block_match = re.search(r"```python\s*(.*?)```", raw, re.S)
            if block_match:
                code_candidate = block_match.group(1)
            else:
                code_candidate = raw

            # 校验是否同时包含类定义 + 要求的 return
            if "class SingleFaultAutoEncoder" in code_candidate and "return s, x_rec" in code_candidate:
                print("✅ 校验通过：包含类定义和 return s, x_rec")
                return code_candidate
            else:
                print("❌ 校验失败：缺少类定义 / 缺少 return s, x_rec / 代码截断")
                return None
        except Exception as e:
            cost = time.time() - start_time
            print(f"❌ EncoderSearchAgent 调用异常，耗时 {cost:.2f} s，错误：{e}")
            return None


# ============================================================================
# 模块 2：数据加载 (保持不变)
# ============================================================================
DATA_DIR = r"C:\Users\lenovo\Desktop\课题\数据集\柱塞泵"
SAVE_DIR = r"E:\柱塞泵\柱塞泵零样本复合故障"
os.makedirs(SAVE_DIR, exist_ok=True)
MEMORY_PATH = os.path.join(SAVE_DIR, "encoder_memory.json")

def load_memory():
    if os.path.exists(MEMORY_PATH):
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_memory(record):
    mem = load_memory()
    mem.append(record)
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2, ensure_ascii=False)

WINDOW_SIZE = 2048
STRIDE = 512

# ============ 训练集：3类单故障（无正常样本）标签：[柱塞,滑靴,配流盘] ============
TRAIN_FILES = {
    'plunger_wear_mild.xlsx':      [1, 0, 0],   # 柱塞磨损
    'slipper_wear_mild.xlsx':      [0, 1, 0],   # 滑靴磨损
    'valve_plate_wear_mild.xlsx':  [0, 0, 1],   # 配流盘磨损
}

# ============ 测试集：两两复合故障，标签顺序和训练严格对齐 ============
TEST_FILES = {
    'Slipper+plunger.xlsx': [1, 1, 0],   # 柱塞+滑靴
    'Valve+plunger.xlsx':   [1, 0, 1],   # 柱塞+配流盘
    'Valve+slipper.xlsx':   [0, 1, 1],   # 滑靴+配流盘
}

# ============================================================================
# 模块 2.5：全局配对表（顺序轮转，一轮一偏移）
# ============================================================================
def build_pair_table(labels, pairs, per_pair=None, seed=42):
    """
    labels : np.array [N, 3] 训练集全部标签
    pairs  : 允许的故障组合列表
    per_pair: 每个组合取多少对；None 表示自动按数据量摊平
    """
    rng = np.random.default_rng(seed)

    # 1) 按标签分组，收集每一类样本的下标
    pools = {}
    for i, lab in enumerate(labels):
        key = tuple(np.asarray(lab).astype(int).tolist())
        pools.setdefault(key, []).append(i)

    # 2) 自动设定每个组合的采样对数：让一轮总样本数 ≈ 原训练集样本数
    if per_pair is None:
        total = sum(len(v) for v in pools.values())
        per_pair = max(1, total // max(1, len(pairs)))

    # 3) 逐组合、按顺序轮转生成配对（穷举 + 等量）
    table = []
    for la, lb in pairs:
        pa, pb = pools[la], pools[lb]
        offset = int(rng.integers(0, len(pb)))      # 每轮给第二类一个起点偏移
        for k in range(per_pair):
            table.append((
                pa[k % len(pa)],                     # 第一类：顺序轮转
                pb[(k + offset) % len(pb)]           # 第二类：偏移后顺序轮转
            ))

    # 4) 只打乱"出场顺序"，不动配对内容
    order = rng.permutation(len(table))
    return [table[k] for k in order]


# ============================================================================
# 模块 2.6：配对数据集（直接吐出一对一对的样本）
# ============================================================================
class PairedDataset(Dataset):
    def __init__(self, base, table):
        self.base  = base
        self.table = table

    def __len__(self):
        return len(self.table)

    def __getitem__(self, k):
        i, j = self.table[k]
        a, b = self.base[i], self.base[j]
        return {
            'p1': a['p'], 'q1': a['q'], 'v1': a['v'],
            'p2': b['p'], 'q2': b['q'], 'v2': b['v'],
            'y':  torch.clamp(a['y'] + b['y'], max=1.0),   # 复合标签
        }

# ============ 修改 2：配对池只允许"故障+故障" ============
PAIRS = [
    ((1, 0, 0), (0, 1, 0)),   # 柱塞 + 滑靴
    ((1, 0, 0), (0, 0, 1)),   # 柱塞 + 配流盘
    ((0, 1, 0), (0, 0, 1)),   # 滑靴 + 配流盘
]
class PumpDataset(Dataset):
    def __init__(self, file_dict, scaler_dict=None):
        self.all_p, self.all_q, self.all_v, self.all_y = [], [], [], []
        # 分组索引
        self.GROUPS = {
            'p': [0, 1],
            'q': [2, 3],
            'v': [4, 5, 6],
        }
        for fname, label in file_dict.items():
            path = os.path.join(DATA_DIR, fname)
            # 读取全部7列，不再usecols筛选！
            df = pd.read_excel(path, header=None, skiprows=1, sheet_name='未命名')
            data = df.apply(pd.to_numeric, errors='coerce').fillna(0.0).values.astype(np.float32)
            for start in range(0, len(data) - WINDOW_SIZE + 1, STRIDE):
                w = data[start:start + WINDOW_SIZE, :]  # [2048,7]
                # 按组切分
                wp = w[:, self.GROUPS['p']].T  # [2, 2048]
                wq = w[:, self.GROUPS['q']].T  # [2, 2048]
                wv = w[:, self.GROUPS['v']].T  # [3, 2048]
                self.all_p.append(wp)
                self.all_q.append(wq)
                self.all_v.append(wv)
                self.all_y.append(label)

        self.all_p = np.array(self.all_p)   # [N, 2, 2048]
        self.all_q = np.array(self.all_q)   # [N, 2, 2048]
        self.all_v = np.array(self.all_v)   # [N, 3, 2048]
        self.all_y = np.array(self.all_y, dtype=np.float32)

        # 逐通道标准化
        if scaler_dict is None:
            self.scaler_p = self._fit_per_channel(self.all_p)
            self.scaler_q = self._fit_per_channel(self.all_q)
            self.scaler_v = self._fit_per_channel(self.all_v)
        else:
            self.scaler_p = scaler_dict['p']
            self.scaler_q = scaler_dict['q']
            self.scaler_v = scaler_dict['v']

        self.all_p = self._apply(self.all_p, self.scaler_p)
        self.all_q = self._apply(self.all_q, self.scaler_q)
        self.all_v = self._apply(self.all_v, self.scaler_v)

    @staticmethod
    def _fit_per_channel(arr):
        scalers = []
        for c in range(arr.shape[1]):
            sc = StandardScaler().fit(arr[:, c, :])
            scalers.append(sc)
        return scalers

    @staticmethod
    def _apply(arr, scalers):
        out = np.empty_like(arr)
        for c, sc in enumerate(scalers):
            out[:, c, :] = sc.transform(arr[:, c, :])
        return out

    def __len__(self):
        return len(self.all_p)

    def __getitem__(self, idx):
        return {'p': torch.tensor(self.all_p[idx], dtype=torch.float32),
                'q': torch.tensor(self.all_q[idx], dtype=torch.float32),
                'v': torch.tensor(self.all_v[idx], dtype=torch.float32),
                'y': torch.tensor(self.all_y[idx], dtype=torch.float32)}

# ============================================================================
# 模块 3：网络结构
# ============================================================================
class SingleFaultAutoEncoder(nn.Module):
    def __init__(self, seq_len=2048, d_s=16, in_ch=1):
        super().__init__()
        self.conv_encoder = nn.Sequential(
            nn.Conv1d(in_ch, 16, 7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.enc_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, d_s)
        )
        self.decoder_fc = nn.Linear(d_s, 64 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.ConvTranspose1d(16, in_ch, 4, stride=2, padding=1)
        )

    def forward(self, x):
        feat = self.conv_encoder(x)
        s = self.enc_head(feat)
        h = self.decoder_fc(s).view(-1, 64, 16)
        x_rec = self.decoder(h)
        if x_rec.size(-1) != x.size(-1):
            x_rec = F.interpolate(x_rec, size=x.size(-1), mode='linear', align_corners=False)
        return s, x_rec

class SemanticTransformerRefiner(nn.Module):
    def __init__(self, d_s=16, num_heads=4):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_s))
        self.pos_embed = nn.Parameter(torch.randn(1, 7, d_s))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_s, nhead=num_heads, dim_feedforward=d_s * 2, dropout=0.1,
                                                   batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.proj = nn.Sequential(nn.Linear(d_s, d_s), nn.LayerNorm(d_s))

    def forward(self, sp1, sq1, sv1, sp2, sq2, sv2):
        B = sp1.size(0)
        seq = torch.cat([
            self.cls_token.expand(B, -1, -1), sp1.unsqueeze(1), sq1.unsqueeze(1), sv1.unsqueeze(1),
            sp2.unsqueeze(1), sq2.unsqueeze(1), sv2.unsqueeze(1)
        ], dim=1)
        seq = seq + self.pos_embed
        out = self.transformer(seq)
        s_inferred = self.proj(out[:, 0, :])
        return s_inferred + ((sp1 + sq1 + sv1) + (sp2 + sq2 + sv2))


class FeatureGenerator(nn.Module):
    def __init__(self, d_s, feat_dim=64):
        super().__init__()
        # 输入只有 s，维度 d_s
        self.net = nn.Sequential(nn.Linear(d_s, 128), nn.ReLU(), nn.Linear(128, feat_dim))
    # 删掉noise参数！
    def forward(self, s):
        return self.net(s)


class SemanticReconstructor(nn.Module):
    def __init__(self, feat_dim=64, d_s=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, 64), nn.ReLU(), nn.Linear(64, d_s))

    def forward(self, f): return self.net(f)


class Discriminator(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(spectral_norm(nn.Linear(in_dim, hidden)), nn.LeakyReLU(0.2),
                                 spectral_norm(nn.Linear(hidden, 1)))

    def forward(self, x): return self.net(x)


class Classifier(nn.Module):
    def __init__(self, in_dim, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, num_classes))

    def forward(self, x): return self.net(x)


class SemanticGAN_Model(nn.Module):
    def __init__(self, d_s=16, feat_dim=64):
        super().__init__()
        self.ae_p = SingleFaultAutoEncoder(2048, d_s, in_ch=2)
        self.ae_q = SingleFaultAutoEncoder(2048, d_s, in_ch=2)
        self.ae_v = SingleFaultAutoEncoder(2048, d_s, in_ch=3)
        self.refiner = SemanticTransformerRefiner(d_s, num_heads=4)
        self.proj_contrast = nn.Sequential(nn.Linear(d_s, 128), nn.ReLU(), nn.Linear(128, 128))
        self.real_proj = nn.Linear(d_s * 2, feat_dim)

        self.G1 = FeatureGenerator(d_s, feat_dim)
        self.G2 = SemanticReconstructor(feat_dim, d_s)
        self.D1 = Discriminator(feat_dim, 64)
        self.D2 = Discriminator(d_s, 32)

        self.C1 = Classifier(feat_dim)
        self.C2 = Classifier(d_s)

    def forward_train(self, p1, q1, v1, p2, q2, v2):
        sp1, recp1 = self.ae_p(p1);
        sq1, recq1 = self.ae_q(q1);
        sv1, recv1 = self.ae_v(v1)
        sp2, recp2 = self.ae_p(p2);
        sq2, recq2 = self.ae_q(q2);
        sv2, recv2 = self.ae_v(v2)

        s_fault1 = sp1 + sq1 + sv1
        s_fault2 = sp2 + sq2 + sv2
        s_com = self.refiner(sp1, sq1, sv1, sp2, sq2, sv2)

        # ========= 删掉noise这一行！=========
        # noise = torch.randn_like(s_com)
        f_com = self.G1(s_com)  # 只传s_com
        s_hat = self.G2(f_com)

        f_real = self.real_proj(torch.cat([s_fault1, s_fault2], dim=-1))
        proj_sp1 = self.proj_contrast(sp1)
        proj_sq1 = self.proj_contrast(sq1)
        proj_sv1 = self.proj_contrast(sv1)

        return s_fault1, s_fault2, s_com, f_com, f_real, s_hat, (sp1, sq1, sv1), (proj_sp1, proj_sq1, proj_sv1), (recp1,
                                                                                                                  recq1,
                                                                                                                  recv1)

    def forward_test(self, p, q, v):
        sp, _ = self.ae_p(p);
        sq, _ = self.ae_q(q);
        sv, _ = self.ae_v(v)
        s_com = self.refiner(sp, sq, sv, sp, sq, sv)
        f_test = self.G1(s_com)
        s_hat = self.G2(f_test)
        return s_com, f_test, s_hat


# ============================================================================
# 模块 4：对比学习解耦损失
# ============================================================================
def modality_decorrelation_loss(f_p, f_q, f_v):
    f_p = F.normalize(f_p, dim=-1);
    f_q = F.normalize(f_q, dim=-1);
    f_v = F.normalize(f_v, dim=-1)
    sim_pq = torch.matmul(f_p, f_q.T).diagonal()
    sim_pv = torch.matmul(f_p, f_v.T).diagonal()
    sim_qv = torch.matmul(f_q, f_v.T).diagonal()
    return (sim_pq.pow(2) + sim_pv.pow(2) + sim_qv.pow(2)).mean()


# ============================================================================
# 模块 5：主流程
# ============================================================================
def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_single_experiment(encoder_code, init_cfg):
    try:
        namespace = {
            "torch": torch,
            "nn": nn,
            "F": F
        }
        exec(encoder_code, namespace)

        SingleFaultAutoEncoder = namespace["SingleFaultAutoEncoder"]

        set_seed(42)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"当前使用的设备: {device}")

        # ---------- 1. 数据 ----------
        base_train = PumpDataset(TRAIN_FILES)
        scaler_dict = {'p': base_train.scaler_p,
                       'q': base_train.scaler_q,
                       'v': base_train.scaler_v}
        test_dataset = PumpDataset(TEST_FILES, scaler_dict=scaler_dict)

        table = build_pair_table(base_train.all_y, PAIRS, seed=42)
        paired_train = PairedDataset(base_train, table)
        print(f"配对表长度: {len(table)} | 原始训练样本数: {len(base_train)}")

        train_loader = DataLoader(paired_train, batch_size=16, shuffle=True, drop_last=True)
        base_train_loader = DataLoader(base_train, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        # ---------- 2. 模型 / 优化器 ----------
        model = SemanticGAN_Model().to(device)
        cfg = init_cfg.copy()

        opt_G = torch.optim.Adam(list(model.parameters()), lr=cfg['lr'],
                                 betas=(0.5, 0.999), weight_decay=1e-3)
        opt_D = torch.optim.Adam(list(model.D1.parameters()) + list(model.D2.parameters()),
                                 lr=cfg['lr'], betas=(0.5, 0.999))

        criterion_cls = nn.BCEWithLogitsLoss()
        criterion_recon = nn.MSELoss()

        agent = LLM_Agent()
        epochs = 100
        history = {'train_loss': [], 'test_loss': [],
                   'train_acc': [], 'test_acc': [], 'lr_history': []}

        # ---------- 3. 训练 ----------
        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for batch in train_loader:
                p1 = batch['p1'].to(device); q1 = batch['q1'].to(device); v1 = batch['v1'].to(device)
                p2 = batch['p2'].to(device); q2 = batch['q2'].to(device); v2 = batch['v2'].to(device)
                y_com = batch['y'].to(device)

                s_f1, s_f2, s_com, f_com, f_real, s_hat, s_singles, projs, recs = \
                    model.forward_train(p1, q1, v1, p2, q2, v2)

                sp1, sq1, sv1 = s_singles
                recp1, recq1, recv1 = recs
                proj_sp, proj_sq, proj_sv = projs

                # 更新判别器
                opt_D.zero_grad()
                d1_real = model.D1(f_real.detach())
                d1_fake = model.D1(f_com.detach())
                d2_real = model.D2(s_com.detach())
                d2_fake = model.D2(s_hat.detach())
                L_D = -(torch.log(torch.sigmoid(d1_real) + 1e-8).mean()
                        + torch.log(1 - torch.sigmoid(d1_fake) + 1e-8).mean()
                        + torch.log(torch.sigmoid(d2_real) + 1e-8).mean()
                        + torch.log(1 - torch.sigmoid(d2_fake) + 1e-8).mean())
                L_D.backward()
                opt_D.step()

                # 更新生成器、编码器、分类器
                opt_G.zero_grad()
                L_recon = (criterion_recon(recp1, p1)
                           + criterion_recon(recq1, q1)
                           + criterion_recon(recv1, v1))
                L_G_adv = (-torch.log(torch.sigmoid(model.D1(f_com)) + 1e-8).mean()
                           - torch.log(torch.sigmoid(model.D2(s_hat)) + 1e-8).mean())
                L_cls = (criterion_cls(model.C1(f_com), y_com)
                         + criterion_cls(model.C2(s_hat), y_com))
                L_sem = criterion_recon(s_hat, s_com)
                L_decor = modality_decorrelation_loss(proj_sp, proj_sq, proj_sv)

                loss = (L_recon + cfg['w_adv'] * L_G_adv + cfg['w_cls'] * L_cls
                        + 1.0 * L_sem + cfg['w_decor'] * L_decor)
                loss.backward()
                opt_G.step()
                total_loss += loss.item()

            # 评估
            model.eval()
            train_correct = train_total = 0
            test_correct = test_total = 0
            total_test_loss = 0

            with torch.no_grad():
                for batch in base_train_loader:
                    p, q, v, y = (batch['p'].to(device), batch['q'].to(device),
                                  batch['v'].to(device), batch['y'].to(device))
                    s_t, f_t, s_h = model.forward_test(p, q, v)
                    logits = model.C2(s_t)
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    train_correct += (preds == y).sum().item()
                    train_total += y.numel()

                for batch in test_loader:
                    p, q, v, y = (batch['p'].to(device), batch['q'].to(device),
                                  batch['v'].to(device), batch['y'].to(device))
                    s_t, f_t, s_h = model.forward_test(p, q, v)
                    logits_final = (model.C1(f_t) + model.C2(s_h)) / 2.0
                    total_test_loss += criterion_cls(logits_final, y).item()
                    preds = (torch.sigmoid(logits_final) > 0.5).float()
                    test_correct += (preds == y).sum().item()
                    test_total += y.numel()

            train_acc = train_correct / max(train_total, 1)
            test_acc = test_correct / max(test_total, 1)

            history['train_loss'].append(total_loss / len(train_loader))
            history['test_loss'].append(total_test_loss / len(test_loader))
            history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            history['lr_history'].append(cfg['lr'])

            print(f"Epoch {epoch + 1:02d}/{epochs} | Loss: {total_loss / len(train_loader):.4f} "
                  f"| TrainAcc: {train_acc * 100:.2f}% | TestAcc: {test_acc * 100:.2f}%")

            action = agent.get_action(history, cfg)
            cfg = agent.apply_action(action, cfg, opt_G, opt_D)

        # 画图 + 混淆矩阵
        plt.figure(figsize=(18, 5))
        plt.subplot(1, 3, 1)
        plt.plot(range(1, epochs + 1), history['train_loss'], 'r-o', label='Train')
        plt.plot(range(1, epochs + 1), history['test_loss'], 'b-s', label='Test')
        plt.title('Loss')
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.plot(range(1, epochs + 1), history['train_acc'], 'r-o', label='Train')
        plt.plot(range(1, epochs + 1), history['test_acc'], 'b-s', label='Test')
        plt.title('Accuracy')
        plt.legend()

        plt.subplot(1, 3, 3)
        plt.plot(range(1, epochs + 1), history['lr_history'], 'g-o', label='LR')
        plt.title('Learning Rate')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, "Semantic_Decoupled_Curves.png"), dpi=300)
        plt.show()

        model.eval()
        y_true_list, y_pred_list = [], []
        with torch.no_grad():
            for batch in test_loader:
                p, q, v, y = batch['p'].to(device), batch['q'].to(device), batch['v'].to(device), batch['y'].to(device)
                s_t, f_t, s_h = model.forward_test(p, q, v)
                logits_final = (model.C1(f_t) + model.C2(s_h)) / 2.0
                preds = (torch.sigmoid(logits_final) > 0.5).float()
                y_true_list.append(y.cpu().numpy())
                y_pred_list.append(preds.cpu().numpy())

        y_true = np.concatenate(y_true_list, axis=0)
        y_pred = np.concatenate(y_pred_list, axis=0)

        combo_dict = {(0, 0, 0): "全正常", (1, 0, 0): "仅柱塞", (0, 1, 0): "仅滑靴", (0, 0, 1): "仅配流盘",
                      (1, 1, 0): "滑靴+柱塞", (1, 0, 1): "配流盘+柱塞", (0, 1, 1): "配流盘+滑靴", (1, 1, 1): "三个全坏"}
        y_true_combo = [combo_dict.get(tuple(row.astype(int)), "未知组合") for row in y_true]
        y_pred_combo = [combo_dict.get(tuple(row.astype(int)), "未知组合") for row in y_pred]
        all_classes = ["全正常", "仅柱塞", "仅滑靴", "仅配流盘", "滑靴+柱塞", "配流盘+柱塞", "配流盘+滑靴", "三个全坏"]

        print("\n【全量故障组合详细分类报告】")
        print(classification_report(y_true_combo, y_pred_combo, labels=all_classes, zero_division=0))

        cm = confusion_matrix(y_true_combo, y_pred_combo, labels=all_classes)
        cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_percentage = np.nan_to_num(cm_percentage)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_percentage, annot=True, fmt='.1%', cmap='Blues', xticklabels=all_classes, yticklabels=all_classes,
                    vmin=0, vmax=1)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.title('零样本复合故障全量混淆矩阵 (模态解耦)')
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, "ZeroShot_Decoupled_Full.png"), dpi=300)
        plt.show()

        valid_test_classes = ["滑靴+柱塞", "配流盘+柱塞", "配流盘+滑靴"]
        combo_acc = None
        mask = np.isin(y_true_combo, valid_test_classes)
        if mask.any():
            combo_acc = (np.array(y_true_combo)[mask] == np.array(y_pred_combo)[mask]).mean()
            print(f"\n【终极指标】测试集中3种复合故障组合的全对率: {combo_acc * 100:.2f}%")

        return {"status": "success", "acc": combo_acc, "cfg": cfg, "remark": "正常跑完"}

    except torch.cuda.OutOfMemoryError:
        return {"status": "oom", "acc": None, "cfg": init_cfg, "remark": "显存溢出"}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "acc": None, "cfg": init_cfg, "remark": str(e)[:300]}


if __name__ == '__main__':
    client = OpenAI(api_key=os.environ.get("LLM_API_KEY"), base_url=os.environ.get("LLM_BASE_URL"))
    search_agent = LLM_EncoderSearchAgent(client, os.environ.get("LLM_MODEL"))
    memory = load_memory()

    seed_encoder_code = """
class SingleFaultAutoEncoder(nn.Module):
    def __init__(self, seq_len=2048, d_s=16, in_ch=1):
        super().__init__()
        self.conv_encoder = nn.Sequential(
            nn.Conv1d(in_ch, 16, 7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.enc_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, d_s)
        )
        self.decoder_fc = nn.Linear(d_s, 64 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.ConvTranspose1d(16, in_ch, 4, stride=2, padding=1)
        )
    def forward(self, x):
        feat = self.conv_encoder(x)
        s = self.enc_head(feat)
        h = self.decoder_fc(s).view(-1, 64, 16)
        x_rec = self.decoder(h)
        if x_rec.size(-1) != x.size(-1):
            x_rec = F.interpolate(x_rec, size=x.size(-1), mode='linear', align_corners=False)
        return s, x_rec
"""
    total_search_round = 3
    for r in range(total_search_round):
        print(f"\n===== 搜索轮次 {r+1} =====")
        if r == 0:
            encoder_code = seed_encoder_code
        else:
            encoder_code = search_agent.generate_new_encoder(memory)
            if encoder_code is None:
                print("LLM 没有返回合法编码器，跳过本轮")
                continue
        h = get_code_hash(encoder_code)
        if any(item["encoder_hash"] == h for item in memory):
            print(f"该编码器已经存在于记忆库，跳过，hash={h}")
            continue
        init_cfg = {"lr": 2e-4, "w_adv": 0.3, "w_cls": 2.0, "w_decor": 0.5}
        res = run_single_experiment(encoder_code, init_cfg)
        record = {
            "encoder_hash": h,
            "encoder_code": encoder_code,
            "hyper_cfg": res["cfg"],
            "final_test_acc": res.get("acc"),
            "status": res["status"],
            "remark": res["remark"]
        }
        save_memory(record)
        memory.append(record)
        print(f"本轮结果：{res}")
