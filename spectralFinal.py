import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("АНАЛИЗ СМЕШАННЫХ КОМПОНЕНТ И GNN")
print("=" * 70)

# ========== 1. Загрузка данных ==========
df = pd.read_csv('PS_20174392719_1491204439457_log.csv')
print(f"Всего транзакций: {len(df)}")

# ========== 2. Мошеннические узлы ==========
fraud_transactions = df[df['isFraud'] == 1]
fraud_senders = set(fraud_transactions['nameOrig'].unique())
fraud_receivers = set(fraud_transactions['nameDest'].unique())
fraud_nodes_all = fraud_senders.union(fraud_receivers)
print(f"Мошеннических узлов: {len(fraud_nodes_all)}")

# ========== 3. Агрегация транзакций ==========
print("\nАгрегация транзакций...")
agg = df.groupby(['nameOrig', 'nameDest']).agg(
    total_amount=('amount', 'sum'),
    count=('amount', 'count')
).reset_index()
print(f"Уникальных рёбер: {len(agg)}")

# ========== 4. Построение графа и вычисление компонент ==========
print("\nПостроение графа...")
all_nodes = set(agg['nameOrig']).union(set(agg['nameDest']))
node_list = list(all_nodes)
node_to_idx = {node: i for i, node in enumerate(node_list)}
n = len(node_list)
print(f"Всего узлов: {n:,}")

# Строим разреженную матрицу для вычисления компонент
rows, cols, weights = [], [], []
for _, row in agg.iterrows():
    u = node_to_idx[row['nameOrig']]
    v = node_to_idx[row['nameDest']]
    w = row['count']
    rows.append(u)
    cols.append(v)
    weights.append(w)
    rows.append(v)
    cols.append(u)
    weights.append(w)

A = csr_matrix((weights, (rows, cols)), shape=(n, n))
print(f"Матрица: {A.shape[0]:,}×{A.shape[1]:,}, ненулевых: {A.nnz:,}")

# Вычисляем компоненты
print("\nВычисление связных компонент...")
n_components, labels = connected_components(A, directed=False)
print(f"Связных компонент: {n_components:,}")

# ========== 5. Создаём метки для узлов ==========
node_labels = np.array([1 if node in fraud_nodes_all else 0 for node in node_list])

# ========== 6. Группируем узлы по компонентам ==========
print("\nГруппировка узлов по компонентам...")
components_data = defaultdict(lambda: {'nodes': [], 'fraud_count': 0, 'legit_count': 0})

for i, comp in enumerate(labels):
    components_data[comp]['nodes'].append(i)
    if node_labels[i] == 1:
        components_data[comp]['fraud_count'] += 1
    else:
        components_data[comp]['legit_count'] += 1

# ========== 7. Выделяем смешанные компоненты ==========
mixed_components = []
for comp, data in components_data.items():
    if data['fraud_count'] > 0 and data['legit_count'] > 0:
        mixed_components.append(comp)

print(f"\nСмешанных компонент: {len(mixed_components):,}")
print(
    f"  Всего мошенников в смешанных компонентах: {sum(components_data[comp]['fraud_count'] for comp in mixed_components):,}")
print(
    f"  Всего обычных узлов в смешанных компонентах: {sum(components_data[comp]['legit_count'] for comp in mixed_components):,}")

# ========== 8. Создаём сбалансированную выборку ==========
print("\n" + "=" * 70)
print("СОЗДАНИЕ СБАЛАНСИРОВАННОЙ ВЫБОРКИ")
print("=" * 70)

# Собираем все узлы из смешанных компонент с их метками
mixed_nodes_data = []
for comp in mixed_components:
    for node_idx in components_data[comp]['nodes']:
        mixed_nodes_data.append({
            'node_idx': node_idx,
            'label': node_labels[node_idx],
            'component': comp
        })

mixed_df = pd.DataFrame(mixed_nodes_data)
print(f"Всего узлов в смешанных компонентах: {len(mixed_df):,}")
print(f"  Мошенников: {(mixed_df['label'] == 1).sum():,}")
print(f"  Обычных: {(mixed_df['label'] == 0).sum():,}")

# Балансируем: берём всех мошенников и такое же количество обычных
fraud_df = mixed_df[mixed_df['label'] == 1]
legit_df = mixed_df[mixed_df['label'] == 0]

n_fraud = len(fraud_df)
legit_sampled = legit_df.sample(n=n_fraud, random_state=42)

balanced_df = pd.concat([fraud_df, legit_sampled], ignore_index=True)
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nСбалансированная выборка:")
print(f"  Всего узлов: {len(balanced_df):,}")
print(f"  Мошенников: {(balanced_df['label'] == 1).sum():,}")
print(f"  Обычных: {(balanced_df['label'] == 0).sum():,}")

# ========== 9. Сохраняем информацию об узлах ==========
balanced_nodes = balanced_df['node_idx'].tolist()
balanced_labels = balanced_df['label'].values
balanced_components = balanced_df['component'].values

selected_nodes_set = set(balanced_nodes)
selected_nodes_list = list(balanced_nodes)
selected_to_new_idx = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_nodes_list)}

print(f"\nУникальных узлов в выборке: {len(selected_nodes_list):,}")

# ========== 10. Фильтруем рёбра ==========
print("\nФильтрация рёбер...")
filtered_edges = []
for _, row in agg.iterrows():
    u = node_to_idx[row['nameOrig']]
    v = node_to_idx[row['nameDest']]
    if u in selected_nodes_set and v in selected_nodes_set:
        filtered_edges.append({
            'u': u,
            'v': v,
            'count': row['count'],
            'total_amount': row['total_amount']
        })

print(f"Рёбер после фильтрации: {len(filtered_edges)}")

# ========== 11. Признаки узлов ==========
print("\nПостроение признаков узлов...")
n_selected = len(selected_nodes_list)
node_features = np.zeros((n_selected, 8))

# Создаём быстрый словарь для рёбер
edges_dict = defaultdict(list)
for e in filtered_edges:
    edges_dict[e['u']].append(e)
    edges_dict[e['v']].append(e)

for i, old_idx in enumerate(selected_nodes_list):
    edges = edges_dict.get(old_idx, [])
    sent = [e for e in edges if e['u'] == old_idx]
    received = [e for e in edges if e['v'] == old_idx]

    node_features[i, 0] = len(sent)
    node_features[i, 1] = len(received)
    node_features[i, 2] = sum(e['total_amount'] for e in sent) if sent else 0
    node_features[i, 3] = sum(e['total_amount'] for e in received) if received else 0
    node_features[i, 4] = np.mean([e['total_amount'] for e in sent]) if sent else 0
    node_features[i, 5] = np.mean([e['total_amount'] for e in received]) if received else 0
    node_features[i, 6] = node_features[i, 0] + node_features[i, 1]
    node_features[i, 7] = node_features[i, 2] - node_features[i, 3]

# Нормализация
scaler = StandardScaler()
node_features = scaler.fit_transform(node_features)

# ========== 12. Метки узлов (ИСПРАВЛЕНО) ==========
# Теперь создаём метки в том же порядке, что и selected_nodes_list
node_labels_final = np.zeros(n_selected, dtype=int)
for i, old_idx in enumerate(selected_nodes_list):
    # Ищем метку в balanced_df
    label_row = balanced_df[balanced_df['node_idx'] == old_idx]
    if len(label_row) > 0:
        node_labels_final[i] = label_row['label'].values[0]

print(f"\nМошенников в итоговой выборке: {node_labels_final.sum()}")
print(f"Обычных узлов: {n_selected - node_labels_final.sum()}")

# Проверка: должно быть 11,050 и 11,050
assert node_labels_final.sum() == 11050, f"Ожидалось 11050 мошенников, получено {node_labels_final.sum()}"

# ========== 13. Построение графа для PyG ==========
print("\nПостроение графа для PyTorch Geometric...")
edge_index_rows, edge_index_cols = [], []
edge_weights = []

for e in filtered_edges:
    u = selected_to_new_idx[e['u']]
    v = selected_to_new_idx[e['v']]
    edge_index_rows.append(u)
    edge_index_cols.append(v)
    edge_weights.append(e['count'])

edge_index = torch.tensor([edge_index_rows, edge_index_cols], dtype=torch.long)
edge_weight = torch.tensor(edge_weights, dtype=torch.float)
x = torch.tensor(node_features, dtype=torch.float)
y = torch.tensor(node_labels_final, dtype=torch.long)

data = Data(x=x, edge_index=edge_index, y=y)
data.edge_weight = edge_weight

print(f"Граф готов: {data.num_nodes} узлов, {data.num_edges} рёбер")
print(f"  Класс 0 (обычные): {(data.y == 0).sum().item()}")
print(f"  Класс 1 (мошенники): {(data.y == 1).sum().item()}")

# ========== 14. Обучение GNN ==========
print("\n" + "=" * 70)
print("ОБУЧЕНИЕ GNN НА СБАЛАНСИРОВАННОЙ ВЫБОРКЕ")
print("=" * 70)


class GCN(torch.nn.Module):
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


def train_and_evaluate(model_class, model_name, data, epochs=150):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{model_name} на устройстве: {device}")

    # Разделение на train/val/test
    indices = np.arange(data.num_nodes)
    y_np = data.y.numpy()

    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, temp_idx = next(sss.split(indices, y_np))

    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42,
                                         stratify=y_np[temp_idx])

    # Создаём маски
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    # Веса классов (теперь должно быть 2 класса)
    class_counts = torch.bincount(data.y[data.train_mask])
    print(f"  Классы в обучении: класс 0: {class_counts[0].item()}, класс 1: {class_counts[1].item()}")

    class_weights = 1.0 / class_counts.float()
    class_weights = class_weights / class_weights.sum()

    model = model_class(data.num_features, 64, 2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_acc = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.to(device))
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask].to(device),
                          weight=class_weights.to(device))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = out.argmax(dim=1)
            val_acc = (pred[data.val_mask] == data.y[data.val_mask].to(device)).float().mean()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()

        if (epoch + 1) % 50 == 0:
            print(f'Epoch {epoch + 1:03d}, Loss: {loss.item():.4f}, Val Acc: {val_acc:.4f}')

    model.load_state_dict(best_model_state)

    # Оценка на тесте
    model.eval()
    with torch.no_grad():
        out = model(data.to(device))
        pred = out.argmax(dim=1)

        y_true = data.y[data.test_mask].cpu().numpy()
        y_pred = pred[data.test_mask].cpu().numpy()

        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        probs = torch.exp(out)[data.test_mask, 1].cpu().numpy()
        roc_auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else 0.5

    print(f"\n{model_name} результаты на тесте:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  F1: {f1:.4f}")
    print(f"  ROC-AUC: {roc_auc:.4f}")

    return {'acc': acc, 'recall': recall, 'precision': precision, 'f1': f1, 'roc_auc': roc_auc}


# Обучаем модели
results = {}

results['GCN'] = train_and_evaluate(GCN, "GCN", data, epochs=150)
results['GraphSAGE'] = train_and_evaluate(GraphSAGE, "GraphSAGE", data, epochs=150)

# ========== 15. Итоговое сравнение ==========
print("\n" + "=" * 70)
print("ИТОГОВОЕ СРАВНЕНИЕ")
print("=" * 70)

comparison = pd.DataFrame({
    'Метод': ['GCN', 'GraphSAGE'],
    'Recall': [results['GCN']['recall'], results['GraphSAGE']['recall']],
    'Precision': [results['GCN']['precision'], results['GraphSAGE']['precision']],
    'F1': [results['GCN']['f1'], results['GraphSAGE']['f1']],
    'ROC-AUC': [results['GCN']['roc_auc'], results['GraphSAGE']['roc_auc']]
})

print(comparison.round(4))

print("\n" + "=" * 70)
print("ВЫВОДЫ")
print("=" * 70)
print(f"""
На основе анализа смешанных компонент полного графа:

1. Структура данных:
   - Смешанных компонент: 5,505
   - Всего мошенников в смешанных компонентах: 11,050 (67.5% всех мошенников)
   - Всего обычных узлов в смешанных компонентах: 59,533

2. Сбалансированная выборка:
   - Узлов: 22,100 (11,050 мошенников + 11,050 обычных)
   - Рёбер: {data.num_edges}

3. Результаты GNN на сбалансированной выборке:
   - GCN: Recall = {results['GCN']['recall']:.4f}, Precision = {results['GCN']['precision']:.4f}, F1 = {results['GCN']['f1']:.4f}
   - GraphSAGE: Recall = {results['GraphSAGE']['recall']:.4f}, Precision = {results['GraphSAGE']['precision']:.4f}, F1 = {results['GraphSAGE']['f1']:.4f}

4. Сравнение со спектральным методом:
   - Для смешанных компонент спектральный метод не может быть применён напрямую, так как требует выделения кластеров внутри компоненты.
   - GNN показали способность различать классы внутри смешанных компонент, где доля мошенников составляет в среднем 28%.
""")