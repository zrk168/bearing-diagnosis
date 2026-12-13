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

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 模块 1：LLM Agent (修复了 action_space 的初始化)
# ============================================================================
os.environ["LLM_API_KEY"] = "sk-6c8d54637e6e4380bc9574d6a4e5a589"
os.environ["LLM_BASE_URL"] = "https://api.deepseek.com/v1"
os.environ["LLM_MODEL"] = "deepseek-chat"


class LLM_Agent:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ.get("LLM_API_KEY"), base_url=os.environ.get("LLM_BASE_URL"))
        self.model = os.environ.get("LLM_MODEL")
        self.action_space = {"set_lr": ("lr", 1e-5, 1e-3)}

    def get_action(self, history):
        recent_acc = history['test_acc'][-2:]
        acc_trend = "上升" if recent_acc[-1] > recent_acc[-2] else "停滞或下降"
        prompt = f"""你是多模态故障诊断专家。
- 最近 Test Acc 趋势：{acc_trend}，当前值：{recent_acc[-1]:.4f}
- 当前学习率: {history['lr_history'][-1]:.6f}
动作：set_lr (范围[1e-5, 1e-3]) 或 continue。
严格输出 JSON，如：{{"action": "set_lr", "value": 0.0001}}"""
        try:
            response = self.client.chat.completions.create(model=self.model,
                                                           messages=[{"role": "user", "content": prompt}],
                                                           temperature=0.1, max_tokens=100)
            text = response.choices[0].message.content
            match = re.search(r'\{.*?\}', text, re.S)
            return json.loads(match.group(0)) if match else {'action': 'continue'}
        except:
            return {'action': 'continue'}

    def apply_action(self, action, cfg, optimizer):
        name = action.get("action")
        if name == "continue" or name not in self.action_space: return cfg
        key, lo, hi = self.action_space[name]
        safe_val = max(lo, min(hi, float(action.get("value", lo))))
        old_val = cfg[key]
        cfg[key] = safe_val
        if key == 'lr':
            for param_group in optimizer.param_groups: param_group['lr'] = safe_val
        print(f"  [Agent] {key}: {old_val} -> {safe_val}")
        return cfg


# ============================================================================
# 模块 2：数据加载 (保持不变)
# ============================================================================
DATA_DIR = r"C:\Users\lenovo\Desktop\课题\数据集\柱塞泵"
SAVE_DIR = r"E:\柱塞泵\柱塞泵零样本复合故障"
os.makedirs(SAVE_DIR, exist_ok=True)
WINDOW_SIZE = 2048
STRIDE = 512

TRAIN_FILES = {'Normal.xlsx': [0, 0, 0], 'plunger_wear_mild.xlsx': [1, 0, 0], 'slipper_wear_mild.xlsx': [0, 1, 0],
               'valve_plate_wear_mild.xlsx': [0, 0, 1]}
TEST_FILES = {'Slipper+plunger.xlsx': [1, 1, 0], 'Valve+plunger.xlsx': [1, 0, 1], 'Valve+slipper.xlsx': [0, 1, 1]}


class PumpDataset(Dataset):
    def __init__(self, file_dict, scaler_dict=None):
        self.all_p, self.all_q, self.all_v, self.all_y = [], [], [], []
        for fname, label in file_dict.items():
            path = os.path.join(DATA_DIR, fname)
            df = pd.read_excel(path, usecols=[0, 3, 6], header=None, skiprows=1, sheet_name='未命名')
            data = df.apply(pd.to_numeric, errors='coerce').fillna(0.0).values.astype(np.float32)
            for start in range(0, len(data) - WINDOW_SIZE + 1, STRIDE):
                w = data[start:start + WINDOW_SIZE, :]
                self.all_p.append(w[:, 0]);
                self.all_q.append(w[:, 1]);
                self.all_v.append(w[:, 2]);
                self.all_y.append(label)

        self.all_p = np.array(self.all_p)[:, None, :]
        self.all_q = np.array(self.all_q)[:, None, :]
        self.all_v = np.array(self.all_v)[:, None, :]
        self.all_y = np.array(self.all_y, dtype=np.float32)

        if scaler_dict is None:
            self.scaler_p = StandardScaler().fit(self.all_p.reshape(-1, WINDOW_SIZE))
            self.scaler_q = StandardScaler().fit(self.all_q.reshape(-1, WINDOW_SIZE))
            self.scaler_v = StandardScaler().fit(self.all_v.reshape(-1, WINDOW_SIZE))
        else:
            self.scaler_p, self.scaler_q, self.scaler_v = scaler_dict['p'], scaler_dict['q'], scaler_dict['v']

        self.all_p = self.scaler_p.transform(self.all_p.reshape(-1, WINDOW_SIZE)).reshape(-1, 1, WINDOW_SIZE)
        self.all_q = self.scaler_q.transform(self.all_q.reshape(-1, WINDOW_SIZE)).reshape(-1, 1, WINDOW_SIZE)
        self.all_v = self.scaler_v.transform(self.all_v.reshape(-1, WINDOW_SIZE)).reshape(-1, 1, WINDOW_SIZE)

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
    def __init__(self, seq_len=2048, d_s=16):
        super().__init__()
        # 卷积提取局部时域特征
        self.conv_encoder = nn.Sequential(
            nn.Conv1d(1, 16, 7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        # LSTM：捕捉长时序依赖，输入通道64，隐藏层64，单层
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        # 双向LSTM输出是 64*2
        self.enc_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64*2, d_s)
        )

        # 解码器部分不变，还原波形
        self.decoder_fc = nn.Linear(d_s, 64 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.ConvTranspose1d(16, 1, 4, stride=2, padding=1)
        )

    def forward(self, x):
        # x: [B,1,2048]
        feat = self.conv_encoder(x) # [B,64,256]
        # LSTM要求 [B, T, C]，调换维度
        feat = feat.permute(0, 2, 1) # [B,256,64]
        lstm_out, _ = self.lstm(feat) # [B,256,128]
        lstm_out = lstm_out.permute(0,2,1) # [B,128,256]
        s = self.enc_head(lstm_out) # [B, d_s]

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
        self.net = nn.Sequential(nn.Linear(d_s + 16, 128), nn.ReLU(), nn.Linear(128, feat_dim))

    def forward(self, s, noise): return self.net(torch.cat([s, noise], dim=-1))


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
        self.ae_p = SingleFaultAutoEncoder(2048, d_s)
        self.ae_q = SingleFaultAutoEncoder(2048, d_s)
        self.ae_v = SingleFaultAutoEncoder(2048, d_s)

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

        noise = torch.randn_like(s_com)
        f_com = self.G1(s_com, noise)
        s_hat = self.G2(f_com)

        f_real = self.real_proj(torch.cat([s_fault1, s_fault2], dim=-1))

        proj_sp1 = self.proj_contrast(sp1)
        proj_sq1 = self.proj_contrast(sq1)
        proj_sv1 = self.proj_contrast(sv1)

        return s_fault1, s_fault2, s_com, f_com, f_real, s_hat, (sp1, sq1, sv1), (proj_sp1, proj_sq1, proj_sv1), (recp1,
                                                                                                                  recq1,
                                                                                                                  recv1)

    def forward_test(self, p, q, v):
        # ★ 核心修复：测试阶段复用 refiner，保持与训练阶段相同的语义空间
        sp, _ = self.ae_p(p);
        sq, _ = self.ae_q(q);
        sv, _ = self.ae_v(v)

        # 把当前特征复制一份作为另一组故障，或者你可以让它去跟正常状态的语义结合
        # 为了维持维度一致，我们将 sp,sq,sv 当作第1组，同时再塞入一份 sp,sq,sv 作为第2组
        s_com = self.refiner(sp, sq, sv, sp, sq, sv)

        f_test = self.G1(s_com, torch.randn_like(s_com))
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
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"当前使用的设备: {device}")

    train_dataset = PumpDataset(TRAIN_FILES)
    scaler_dict = {'p': train_dataset.scaler_p, 'q': train_dataset.scaler_q, 'v': train_dataset.scaler_v}
    test_dataset = PumpDataset(TEST_FILES, scaler_dict=scaler_dict)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    model = SemanticGAN_Model().to(device)
    cfg = {'lr': 2e-4}
    opt_G = torch.optim.Adam(list(model.parameters()), lr=cfg['lr'], betas=(0.5, 0.999), weight_decay=1e-3)
    opt_D = torch.optim.Adam(list(model.D1.parameters()) + list(model.D2.parameters()), lr=cfg['lr'],
                             betas=(0.5, 0.999))

    criterion_cls = nn.BCEWithLogitsLoss()
    criterion_recon = nn.MSELoss()

    # 你把大模型关了就关了，我这里保留实例化，但不调用它的代码
    agent = LLM_Agent()

    epochs = 100
    history = {'train_loss': [], 'test_loss': [], 'train_acc': [], 'test_acc': [], 'lr_history': []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            p, q, v, y = batch['p'].to(device), batch['q'].to(device), batch['v'].to(device), batch['y'].to(device)

            # ★ 强制配对不同的单故障
            B = p.size(0)
            idx_1 = torch.arange(B, device=device)
            idx_2 = torch.zeros(B, dtype=torch.long, device=device)

            for i in range(B):
                diff_idx = torch.where(torch.abs(y[i] - y).sum(dim=1) > 0)[0]
                if len(diff_idx) > 0:
                    idx_2[i] = diff_idx[torch.randint(len(diff_idx), (1,)).item()]
                else:
                    idx_2[i] = i

            p1, q1, v1, y1 = p[idx_1], q[idx_1], v[idx_1], y[idx_1]
            p2, q2, v2, y2 = p[idx_2], q[idx_2], v[idx_2], y[idx_2]
            y_com = torch.clamp(y1 + y2, max=1.0)

            s_f1, s_f2, s_com, f_com, f_real, s_hat, s_singles, projs, recs = model.forward_train(p1, q1, v1, p2, q2,
                                                                                                  v2)
            sp1, sq1, sv1 = s_singles
            recp1, recq1, recv1 = recs
            proj_sp, proj_sq, proj_sv = projs

            # 1. 更新判别器
            opt_D.zero_grad()
            d1_real = model.D1(f_real.detach())
            d1_fake = model.D1(f_com.detach())
            d2_real = model.D2(s_com.detach())
            d2_fake = model.D2(s_hat.detach())
            L_D = -(torch.log(torch.sigmoid(d1_real) + 1e-8).mean() + torch.log(
                1 - torch.sigmoid(d1_fake) + 1e-8).mean()
                    + torch.log(torch.sigmoid(d2_real) + 1e-8).mean() + torch.log(
                        1 - torch.sigmoid(d2_fake) + 1e-8).mean())
            L_D.backward()
            opt_D.step()

            # 2. 更新生成器/编码器
            opt_G.zero_grad()
            L_recon = criterion_recon(recp1, p1) + criterion_recon(recq1, q1) + criterion_recon(recv1, v1)
            L_G_adv = -torch.log(torch.sigmoid(model.D1(f_com)) + 1e-8).mean() - torch.log(
                torch.sigmoid(model.D2(s_hat)) + 1e-8).mean()
            L_cls = criterion_cls(model.C1(f_com), y_com) + criterion_cls(model.C2(s_hat), y_com)
            L_sem = criterion_recon(s_hat, s_com)
            L_decorrelation = modality_decorrelation_loss(proj_sp, proj_sq, proj_sv)

            loss = L_recon + 0.5 * L_G_adv + 2.0 * L_cls + 1.0 * L_sem + 0.5 * L_decorrelation
            loss.backward()
            opt_G.step()
            total_loss += loss.item()

        # ================== 评估 ==================
        model.eval()
        train_correct, train_total = 0, 0
        test_correct, test_total = 0, 0
        total_test_loss = 0

        with torch.no_grad():
            for batch in train_loader:
                p, q, v, y = batch['p'].to(device), batch['q'].to(device), batch['v'].to(device), batch['y'].to(device)
                s_t, f_t, s_h = model.forward_test(p, q, v)
                logits = model.C2(s_t)
                preds = (torch.sigmoid(logits) > 0.5).float()
                train_correct += (preds == y).sum().item()
                train_total += y.numel()

            for batch in test_loader:
                p, q, v, y = batch['p'].to(device), batch['q'].to(device), batch['v'].to(device), batch['y'].to(device)
                s_t, f_t, s_h = model.forward_test(p, q, v)
                logits_final = (model.C1(f_t) + model.C2(s_h)) / 2.0
                total_test_loss += criterion_cls(logits_final, y).item()
                preds = (torch.sigmoid(logits_final) > 0.5).float()
                test_correct += (preds == y).sum().item()
                test_total += y.numel()

        train_acc = train_correct / train_total
        test_acc = test_correct / test_total
        history['train_loss'].append(total_loss / len(train_loader))
        history['test_loss'].append(total_test_loss / len(test_loader))
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['lr_history'].append(cfg['lr'])

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | Loss: {total_loss / len(train_loader):.4f} | TrainAcc: {train_acc * 100:.2f}% | TestAcc: {test_acc * 100:.2f}%")

    # ======================== 绘制训练曲线 ========================
    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1)
    plt.plot(range(1, epochs + 1), history['train_loss'], 'r-o', label='Train')
    plt.plot(range(1, epochs + 1), history['test_loss'], 'b-s', label='Test')
    plt.title('Loss');
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(range(1, epochs + 1), history['train_acc'], 'r-o', label='Train')
    plt.plot(range(1, epochs + 1), history['test_acc'], 'b-s', label='Test')
    plt.title('Accuracy');
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(range(1, epochs + 1), history['lr_history'], 'g-o', label='LR')
    plt.title('Learning Rate');
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Semantic_Decoupled_Curves.png"), dpi=300)
    plt.show()

    # ======================== 全量混淆矩阵 ========================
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
    plt.xticks(rotation=45, ha='right');
    plt.yticks(rotation=0)
    plt.title('零样本复合故障全量混淆矩阵 (模态解耦)')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "ZeroShot_Decoupled_Full.png"), dpi=300)
    plt.show()

    valid_test_classes = ["滑靴+柱塞", "配流盘+柱塞", "配流盘+滑靴"]
    mask = np.isin(y_true_combo, valid_test_classes)
    if mask.any():
        combo_acc = (np.array(y_true_combo)[mask] == np.array(y_pred_combo)[mask]).mean()
        print(f"\n【终极指标】测试集中3种复合故障组合的全对率: {combo_acc * 100:.2f}%")


if __name__ == '__main__':
    main()
