from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os

app = Flask(__name__)
CORS(app)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "toguz_rl_best.pth"

# =========================================================
# 1. ЛОГИКА ИГРЫ (Нужна для симуляций MCTS)
# =========================================================
def next_pos(side, index):
    return (1 - side, 0) if index == 8 else (side, index + 1)

def can_make_tuz(player, pit, tuz):
    opp = 1 - player
    if tuz[player] is not None or pit == 8: return False
    if tuz[opp] is not None and tuz[opp] == pit: return False
    return True

def make_move(player, pit, board, kazans, tuz):
    stones = board[player][pit]
    if stones == 0: return False
    
    if stones == 1:
        board[player][pit] = 0; s = 1; side, idx = next_pos(player, pit)
    else:
        board[player][pit] = 1; s = stones - 1; side, idx = next_pos(player, pit)

    l_side, l_idx = side, idx
    while s > 0:
        if (side == 1 and tuz[0] == idx): kazans[0] += 1
        elif (side == 0 and tuz[1] == idx): kazans[1] += 1
        else: board[side][idx] += 1
        s -= 1
        if s > 0: side, idx = next_pos(side, idx); l_side, l_idx = side, idx

    opp = 1 - player
    if (l_side == 1 and tuz[0] == l_idx) or (l_side == 0 and tuz[1] == l_idx):
        return True

    if l_side == opp:
        cnt = board[l_side][l_idx]
        if cnt % 2 == 0:
            kazans[player] += cnt; board[l_side][l_idx] = 0
        elif cnt == 3 and can_make_tuz(player, l_idx, tuz):
            tuz[player] = l_idx; kazans[player] += 3; board[l_side][l_idx] = 0
    return True

def game_over(board, kazans):
    if kazans[0] >= 82 or kazans[1] >= 82: return True
    if all(x==0 for x in board[0]): kazans[1] += sum(board[1]); return True
    if all(x==0 for x in board[1]): kazans[0] += sum(board[0]); return True
    return False

# =========================================================
# 2. АРХИТЕКТУРА НЕЙРОСЕТИ
# =========================================================
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        res = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += res
        return F.relu(out)

class ToguzZeroResNet(nn.Module):
    def __init__(self, num_res_blocks=5, num_channels=64):
        super().__init__()
        self.start_conv = nn.Conv1d(2, num_channels, kernel_size=3, padding=1)
        self.bn_start = nn.BatchNorm1d(num_channels)
        self.res_blocks = nn.ModuleList([ResBlock(num_channels) for _ in range(num_res_blocks)])
        self.policy_conv = nn.Conv1d(num_channels, 16, kernel_size=1)
        self.policy_bn = nn.BatchNorm1d(16)
        self.policy_fc = nn.Linear(16 * 18, 9)
        self.value_conv = nn.Conv1d(num_channels, 4, kernel_size=1)
        self.value_bn = nn.BatchNorm1d(4)
        self.value_fc1 = nn.Linear(4 * 18 + 2, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x, kazans):
        out = F.relu(self.bn_start(self.start_conv(x)))
        for block in self.res_blocks: out = block(out)
        p = F.relu(self.policy_bn(self.policy_conv(out)))
        p = self.policy_fc(p.view(p.size(0), -1))
        v = F.relu(self.value_bn(self.value_conv(out)))
        v = torch.cat([v.view(v.size(0), -1), kazans], dim=1)
        v = F.relu(self.value_fc1(v))
        return p, torch.tanh(self.value_fc2(v))

# =========================================================
# 3. MCTS (КАЛЬКУЛЯТОР)
# =========================================================
def encode_board(player, board, kazans, tuz):
    opp = 1 - player
    fb = board[player] + board[opp]
    tm = np.zeros(18, dtype=np.float32)
    if tuz[player] is not None: tm[tuz[player]] = 1.0
    if tuz[opp] is not None: tm[tuz[opp]] = -1.0
    x = torch.tensor(np.stack([fb, tm], axis=0), dtype=torch.float32).unsqueeze(0).to(DEVICE) / 20.0
    k = torch.tensor([kazans[player], kazans[opp]], dtype=torch.float32).unsqueeze(0).to(DEVICE) / 81.0
    return x, k

class MCTSNode:
    def __init__(self, parent=None, prior=0):
        self.parent = parent
        self.children = {}
        self.visit_count = 0
        self.value_sum = 0
        self.prior = prior
    def value(self):
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0

class MCTS:
    def __init__(self, model):
        self.model = model

    def search(self, board, kazans, tuz, player, simulations=1000):
        root = MCTSNode()
        self._expand(root, board, kazans, tuz, player)

        for _ in range(simulations):
            node = root
            s_b, s_k, s_t = [r[:] for r in board], kazans[:], tuz[:]
            s_p = player
            path = [node]
            
            while len(node.children) > 0:
                move, node = self._select_child(node)
                make_move(s_p, move, s_b, s_k, s_t)
                s_p = 1 - s_p
                path.append(node)

            value = 0
            if not game_over(s_b, s_k):
                value = self._expand(node, s_b, s_k, s_t, s_p)
            else:
                if s_k[s_p] > s_k[1-s_p]: value = 1.0
                elif s_k[s_p] < s_k[1-s_p]: value = -1.0

            for node in reversed(path):
                node.value_sum += value
                node.visit_count += 1
                value = -value

        counts = {m: node.visit_count for m, node in root.children.items()}
        tot = sum(counts.values())
        return {m: c / tot for m, c in counts.items()}

    def _select_child(self, node):
        best_score = -float('inf'); best_move = -1; best_child = None
        c_puct = 3.0 # Высокое любопытство
        for move, child in node.children.items():
            u = c_puct * child.prior * math.sqrt(node.visit_count) / (1 + child.visit_count)
            score = -child.value() + u
            if score > best_score:
                best_score = score; best_move = move; best_child = child
        return best_move, best_child

    def _expand(self, node, board, kazans, tuz, player):
        x, k = encode_board(player, board, kazans, tuz)
        with torch.no_grad():
            logits, value = self.model(x, k)
        valid = [i for i in range(9) if board[player][i] > 0]
        mask = torch.tensor([-float('inf')]*9).to(DEVICE)
        mask[valid] = 0
        probs = torch.softmax(logits[0] + mask, dim=0).cpu().numpy()
        for move in valid: node.children[move] = MCTSNode(parent=node, prior=probs[move])
        return value.item()

# =========================================================
# 4. ИНИЦИАЛИЗАЦИЯ FLASK И МОДЕЛИ
# =========================================================
print("🔄 Загрузка модели QumalaqAI...")
model = ToguzZeroResNet(num_res_blocks=5).to(DEVICE)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✅ Модель успешно загружена!")
else:
    print(f"❌ ОШИБКА: Файл {MODEL_PATH} не найден!")

mcts = MCTS(model)

# =========================================================
# 5. API ENDPOINT ДЛЯ СВЯЗИ С JS
# =========================================================
@app.route('/get_ai_move', methods=['POST'])
def get_ai_move():
    data = request.json
    pits_js = data['pits']       # [18]
    kazans_js = data['kazans']   # [2]
    tuzdyk_js = data['tuzdyk']   # [2]
    
    # 1. ПЕРЕВОД КООРДИНАТ (JS -> Python)
    board_p0 = pits_js[0:9][::-1]  # ИИ
    board_p1 = pits_js[9:18]       # Человек
    board = [board_p0, board_p1]
    
    kazans = [kazans_js[0], kazans_js[1]]
    
    tuz_p0 = (tuzdyk_js[0] - 9) if tuzdyk_js[0] != -1 else None
    tuz_p1 = (8 - tuzdyk_js[1]) if tuzdyk_js[1] != -1 else None
    tuz = [tuz_p0, tuz_p1]
    
    # 2. ПРОСЧЕТ ХОДА
    print("\n🤔 ИИ рассчитывает ход...")
    # Количество симуляций. 2000 — уровень сильного игрока (занимает пару секунд)
    mcts_probs = mcts.search(board, kazans, tuz, player=0, simulations=2000)
    best_move_python = max(mcts_probs, key=mcts_probs.get)
    
    # 3. ПЕРЕВОД КООРДИНАТ (Python -> JS)
    best_move_js = 8 - best_move_python
    print(f"🎯 ИИ выбрал ход: лунка {best_move_python + 1} (Индекс JS: {best_move_js})")
    
    return jsonify({"move": best_move_js})

if __name__ == '__main__':
    app.run(port=5000)