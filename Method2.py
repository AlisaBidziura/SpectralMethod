import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, GAT
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# Для воспроизводимости
torch.manual_seed(42)
np.random.seed(42)

print("=" * 60)
print("ЗАГРУЗКА ДАННЫХ")
print("=" * 60)

# ========== 1. Загрузка данных ==========
df = pd.read_csv('PS_20174392719_1491204439457_log.csv')
print(f"Всего транзакций: {len(df)}")

# ========== 2. Мошеннические узлы (отправители + получатели) ==========
fraud_transactions = df[df['isFraud'] == 1]
fraud_senders = set(fraud_transactions['nameOrig'].unique())
fraud_receivers = set(fraud_transactions['nameDest'].unique())
fraud_nodes_all = fraud_senders.union(fraud_receivers)
print(f"Всего мошеннических узлов: {len(fraud_nodes_all)}")
print(f"  Из них C-счетов: {sum(1 for n in fraud_nodes_all if str(n).startswith('C'))}")
print(f"  Из них M-счетов: {sum(1 for n in fraud_nodes_all if str(n).startswith('M'))}")

# ========== 3. Агрегация транзакций ==========
print("\nАгрегация транзакций...")
agg = df.groupby(['nameOrig', 'nameDest']).agg(
    total_amount=('amount', 'sum'),
    count=('amount', 'count'),
    fraud=('isFraud', 'max')
).reset_index()
print(f"Уникальных рёбер: {len(agg)}")

# ========== 4. Отбор узлов ==========
print("\nОтбор узлов...")
MAX_NODES = 70000

# Считаем степени
degree_counter = Counter()
for _, row in agg.iterrows():
    degree_counter[row['nameOrig']] += 1
    degree_counter[row['nameDest']] += 1

# Все узлы
all_nodes = set(agg['nameOrig']).union(set(agg['nameDest']))
print(f"Всего уникальных узлов: {len(all_nodes)}")

# Мошеннические узлы
fraud_nodes_list = list(fraud_nodes_all)

# Обычные узлы, отсортированные по степени
non_fraud_nodes = [node for node in all_nodes if node not in fraud_nodes_all]
non_fraud_sorted = sorted(non_fraud_nodes, key=lambda x: degree_counter.get(x, 0), reverse=True)

# Формируем выборку
n_fraud = len(fraud_nodes_list)
n_non_fraud = min(MAX_NODES - n_fraud, len(non_fraud_sorted))
selected_non_fraud = non_fraud_sorted[:n_non_fraud]

selected_nodes = fraud_nodes_list + selected_non_fraud
selected_nodes_set = set(selected_nodes)
print(f"Выбрано узлов: {len(selected_nodes)} (мошенников: {n_fraud}, обычных: {n_non_fraud})")

# ========== 5. Фильтруем рёбра ==========
print("\nФильтрация рёбер...")
filtered_edges = agg[(agg['nameOrig'].isin(selected_nodes_set)) & (agg['nameDest'].isin(selected_nodes_set))]
print(f"Рёбер после фильтрации: {len(filtered_edges)}")

if len(filtered_edges) == 0:
    print("ОШИБКА: нет рёбер после фильтрации. Увеличьте MAX_NODES.")
    exit()

# ========== 6. Построение признаков узлов ==========
print("\nПостроение признаков узлов...")
node_to_idx = {node: i for i, node in enumerate(selected_nodes)}
n = len(selected_nodes)

# Инициализируем массивы для признаков
node_features = np.zeros((n, 8))  # 8 признаков

for i, node in enumerate(selected_nodes):
    # Транзакции, где узел выступает отправителем
    sent = filtered_edges[filtered_edges['nameOrig'] == node]
    # Транзакции, где узел выступает получателем
    received = filtered_edges[filtered_edges['nameDest'] == node]

    # Признаки
    node_features[i, 0] = len(sent)  # количество исходящих
    node_features[i, 1] = len(received)  # количество входящих
    node_features[i, 2] = sent['total_amount'].sum() if len(sent) > 0 else 0  # исходящий объём
    node_features[i, 3] = received['total_amount'].sum() if len(received) > 0 else 0  # входящий объём
    node_features[i, 4] = sent['total_amount'].mean() if len(sent) > 0 else 0  # средняя сумма исходящих
    node_features[i, 5] = received['total_amount'].mean() if len(received) > 0 else 0  # средняя сумма входящих
    node_features[i, 6] = node_features[i, 0] + node_features[i, 1]  # общая степень
    node_features[i, 7] = node_features[i, 2] - node_features[i, 3]  # чистый поток

# Нормализуем признаки
scaler = StandardScaler()
node_features = scaler.fit_transform(node_features)

# ========== 7. Метки узлов ==========
node_labels = np.array([1 if node in fraud_nodes_all else 0 for node in selected_nodes], dtype=int)
print(f"Мошеннических узлов в выборке: {node_labels.sum()}")

# ========== 8. Построение графа для PyTorch Geometric ==========
print("\nПостроение графа...")
edge_index_rows, edge_index_cols = [], []
edge_weights = []

for _, row in filtered_edges.iterrows():
    u = node_to_idx[row['nameOrig']]
    v = node_to_idx[row['nameDest']]
    w = row['count']
    edge_index_rows.append(u)
    edge_index_cols.append(v)
    edge_weights.append(w)

# Преобразуем в тензоры
edge_index = torch.tensor([edge_index_rows, edge_index_cols], dtype=torch.long)
edge_weight = torch.tensor(edge_weights, dtype=torch.float)
x = torch.tensor(node_features, dtype=torch.float)
y = torch.tensor(node_labels, dtype=torch.long)

print(f"Исходный граф: {x.shape[0]} узлов, {edge_index.shape[1]} рёбер")

# ========== 9. Удаление изолированных узлов (ИСПРАВЛЕННАЯ ВЕРСИЯ) ==========
print("\nУдаление изолированных узлов...")

# Вычисляем степень каждого узла
degree = torch.zeros(x.shape[0], dtype=torch.long)
for i in range(edge_index.shape[1]):
    degree[edge_index[0, i]] += 1
    degree[edge_index[1, i]] += 1

# Находим узлы с ненулевой степенью
non_isolated_mask = degree > 0
isolated_count = (~non_isolated_mask).sum().item()
print(f"Изолированных узлов: {isolated_count}")

if isolated_count > 0:
    # Получаем индексы узлов, которые остаются
    old_indices = torch.where(non_isolated_mask)[0]
    new_indices = torch.arange(len(old_indices), dtype=torch.long)

    # Создаём маппинг старых индексов в новые
    old_to_new = torch.full((x.shape[0],), -1, dtype=torch.long)
    old_to_new[old_indices] = new_indices

    # Фильтруем узлы
    x = x[non_isolated_mask]
    y = y[non_isolated_mask]

    # Фильтруем рёбра (оставляем только те, где оба конца не изолированы)
    valid_edges_mask = (old_to_new[edge_index[0]] != -1) & (old_to_new[edge_index[1]] != -1)
    edge_index = edge_index[:, valid_edges_mask]
    edge_weight = edge_weight[valid_edges_mask]

    # Переиндексируем рёбра
    edge_index = torch.stack([
        old_to_new[edge_index[0]],
        old_to_new[edge_index[1]]
    ], dim=0)

    print(f"После удаления: {x.shape[0]} узлов, {edge_index.shape[1]} рёбер")

if x.shape[0] < 10:
    print("Слишком мало узлов для обучения GNN. Увеличьте MAX_NODES.")
    exit()

# Создаём объект Data
data = Data(x=x, edge_index=edge_index, y=y)
data.edge_weight = edge_weight

print(f"\nГраф готов:")
print(f"  Узлов: {data.num_nodes}")
print(f"  Рёбер: {data.num_edges}")
print(f"  Признаков на узел: {data.num_features}")
print(f"  Классов: {len(torch.unique(data.y))}")
print(f"  Мошенников: {data.y.sum().item()}, обычных: {data.num_nodes - data.y.sum().item()}")


# ========== 10. Определение архитектур GNN ==========

class GCN(torch.nn.Module):
    """Графовая свёрточная сеть"""

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)


class GraphSAGE(torch.nn.Module):
    """GraphSAGE с агрегацией mean"""

    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super(GraphSAGE, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)


class GAT(torch.nn.Module):
    """Graph Attention Network"""

    def __init__(self, in_channels, hidden_channels, out_channels, heads=4, dropout=0.5):
        super(GAT, self).__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, dropout=dropout, concat=False)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

    # ========== 11. Функции обучения и оценки ==========

    def train_model(model, data, epochs=200, lr=0.01, weight_decay=5e-4):
        """Обучение модели с учётом дисбаланса классов"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Используется устройство: {device}")
        model = model.to(device)
        data = data.to(device)

        num_nodes = data.num_nodes

        # Проверка на достаточное количество узлов
        if num_nodes < 100:
            print("Предупреждение: слишком мало узлов для корректного обучения")

        # Стратифицированное разделение
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)

        indices = np.arange(num_nodes)
        y_np = data.y.cpu().numpy()

        # Проверка, что есть оба класса в выборке
        unique_classes = np.unique(y_np)
        if len(unique_classes) < 2:
            print(f"ОШИБКА: в данных только один класс {unique_classes}")
            return None

        train_idx, test_idx = next(sss.split(indices, y_np))

        # Дальнейшее разделение тестовой на валидационную и тестовую
        val_idx, test_idx = train_test_split(test_idx, test_size=0.5, random_state=42,
                                             stratify=y_np[test_idx])

        # Создаём маски
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)

        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

        # Веса классов для борьбы с дисбалансом
        class_counts = torch.bincount(data.y[data.train_mask])
        if len(class_counts) >= 2:
            class_weights = 1.0 / class_counts.float()
            class_weights = class_weights / class_weights.sum()
        else:
            class_weights = torch.tensor([0.5, 0.5], device=device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val_acc = 0
        best_model_state = None

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            out = model(data)
            loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask], weight=class_weights.to(device))
            loss.backward()
            optimizer.step()

            # Оценка
            model.eval()
            with torch.no_grad():
                pred = out.argmax(dim=1)
                train_acc = (pred[data.train_mask] == data.y[data.train_mask]).float().mean()
                val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean()

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_state = model.state_dict().copy()

            if (epoch + 1) % 50 == 0:
                print(
                    f'Epoch {epoch + 1:03d}, Loss: {loss.item():.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')

        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        return model

    def evaluate_model(model, data):
        """Оценка модели на тестовой выборке"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        data = data.to(device)

        model.eval()
        with torch.no_grad():
            out = model(data)
            pred = out.argmax(dim=1)

            y_true = data.y[data.test_mask].cpu().numpy()
            y_pred = pred[data.test_mask].cpu().numpy()

            # Проверка на наличие обоих классов в тестовой выборке
            if len(np.unique(y_true)) < 2:
                print("Предупреждение: в тестовой выборке только один класс")
                return {
                    'accuracy': accuracy_score(y_true, y_pred),
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0,
                    'roc_auc': 0.5
                }

            acc = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            # ROC-AUC
            probs = torch.exp(out)[data.test_mask, 1].cpu().numpy()
            roc_auc = roc_auc_score(y_true, probs)

        return {
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc
        }

    # ========== 12. Обучение моделей ==========
    print("\n" + "=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛЕЙ")
    print("=" * 60)

    results_dict = {}

    # GCN
    print("\n" + "-" * 40)
    print("Обучение GCN...")
    print("-" * 40)
    try:
        model_gcn = GCN(in_channels=data.num_features, hidden_channels=64, out_channels=2)
        model_gcn = train_model(model_gcn, data, epochs=200)
        if model_gcn is not None:
            results_gcn = evaluate_model(model_gcn, data)
            results_dict['GCN'] = results_gcn
            print(
                f"GCN - Recall: {results_gcn['recall']:.4f}, Precision: {results_gcn['precision']:.4f}, F1: {results_gcn['f1']:.4f}")
    except Exception as e:
        print(f"Ошибка при обучении GCN: {e}")

    # GraphSAGE
    print("\n" + "-" * 40)
    print("Обучение GraphSAGE...")
    print("-" * 40)
    try:
        model_sage = GraphSAGE(in_channels=data.num_features, hidden_channels=64, out_channels=2)
        model_sage = train_model(model_sage, data, epochs=200)
        if model_sage is not None:
            results_sage = evaluate_model(model_sage, data)
            results_dict['GraphSAGE'] = results_sage
            print(
                f"GraphSAGE - Recall: {results_sage['recall']:.4f}, Precision: {results_sage['precision']:.4f}, F1: {results_sage['f1']:.4f}")
    except Exception as e:
        print(f"Ошибка при обучении GraphSAGE: {e}")

    # GAT
    print("\n" + "-" * 40)
    print("Обучение GAT...")
    print("-" * 40)
    try:
        model_gat = GAT(in_channels=data.num_features, hidden_channels=32, out_channels=2, heads=4)
        model_gat = train_model(model_gat, data, epochs=200)
        if model_gat is not None:
            results_gat = evaluate_model(model_gat, data)
            results_dict['GAT'] = results_gat
            print(
                f"GAT - Recall: {results_gat['recall']:.4f}, Precision: {results_gat['precision']:.4f}, F1: {results_gat['f1']:.4f}")
    except Exception as e:
        print(f"Ошибка при обучении GAT: {e}")

    # ========== 13. Сравнение результатов ==========
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
    print("=" * 60)

    if results_dict:
        results_df = pd.DataFrame(results_dict).T
        print(results_df.round(4))

        print("\n" + "=" * 60)
        print("СРАВНЕНИЕ СО СПЕКТРАЛЬНЫМИ МЕТОДАМИ")
        print("=" * 60)
        print(f"Спектральная кластеризация (кластерная принадлежность): Recall = 1.000, Precision = 0.998, F1 = 0.999")
        print(f"Спектральный метод (аномальная энергия): Recall = 0.007, Precision = 0.951, F1 = 0.014")

        # Добавляем сравнение в DataFrame
        spectral_results = pd.DataFrame({
            'recall': [1.000, 0.007],
            'precision': [0.998, 0.951],
            'f1': [0.999, 0.014],
            'accuracy': [0.998, 0.672]  # примерные значения
        }, index=['Спектральная кластеризация', 'Аномальная энергия'])

        print("\nИтоговое сравнение всех методов:")
        final_df = pd.concat(
            [results_df[['recall', 'precision', 'f1']], spectral_results[['recall', 'precision', 'f1']]])
        print(final_df.round(4))
    else:
        print("Не удалось обучить ни одну модель GNN.")