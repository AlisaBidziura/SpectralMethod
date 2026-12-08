import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix, diags
from scipy.sparse.linalg import eigsh
import networkx as nx
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import confusion_matrix, classification_report, adjusted_rand_score
import warnings

from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# Загрузка датасета
#df = pd.read_csv('PS_20174392719_1491204439457_log.csv')
#print(f"Всего транзакций: {len(df)}")
#print(df.head())
#print(df['isFraud'].value_counts())


# ========== 1. Загрузка ==========
df = pd.read_csv('PS_20174392719_1491204439457_log.csv')
print(f"Всего транзакций: {len(df)}")

# ========== 2. Новая логика меток: и отправители, и получатели ==========
# Находим всех участников мошеннических транзакций
fraud_transactions = df[df['isFraud'] == 1]

# Отправители мошеннических транзакций
fraud_senders = set(fraud_transactions['nameOrig'].unique())

# Получатели мошеннических транзакций (тоже помечаем как "вовлечённые")
fraud_receivers = set(fraud_transactions['nameDest'].unique())

# Объединяем
fraud_nodes_all = fraud_senders.union(fraud_receivers)
print(f"Всего мошеннических узлов (отправители + получатели): {len(fraud_nodes_all)}")
print(f"  Из них C-счетов (клиенты): {sum(1 for n in fraud_nodes_all if n.startswith('C'))}")
print(f"  Из них M-счетов (мерчанты): {sum(1 for n in fraud_nodes_all if n.startswith('M'))}")

# ========== 3. Все транзакции (оставляем все типы) ==========
# Для построения графа используем все транзакции
agg = df.groupby(['nameOrig', 'nameDest']).agg(
    total_amount=('amount', 'sum'),
    count=('amount', 'count'),
    fraud=('isFraud', 'max')
).reset_index()
print(f"Уникальных рёбер: {len(agg)}")

# ========== 4. Все узлы ==========
all_nodes = set(agg['nameOrig']).union(set(agg['nameDest']))
print(f"Всего уникальных узлов: {len(all_nodes)}")

# ========== 5. Отбор узлов: ВСЕ мошеннические + топ по степени среди остальных ==========
MAX_NODES = 50000  # немного уменьшим для лучшей связности

# Мошеннические узлы (все, кто участвовал в мошеннических транзакциях)
fraud_nodes_list = list(fraud_nodes_all)
print(f"Мошеннических узлов: {len(fraud_nodes_list)}")

# Остальные узлы
non_fraud_nodes = [node for node in all_nodes if node not in fraud_nodes_all]

# Для обычных узлов используем отбор по степени (количеству связей)
# Сначала посчитаем степень
from collections import Counter

degree_counter = Counter()
for _, row in agg.iterrows():
    degree_counter[row['nameOrig']] += 1
    degree_counter[row['nameDest']] += 1

# Сортируем обычные узлы по степени
non_fraud_sorted = sorted(non_fraud_nodes, key=lambda x: degree_counter.get(x, 0), reverse=True)

# Берём топ
n_fraud = len(fraud_nodes_list)
n_non_fraud = min(MAX_NODES - n_fraud, len(non_fraud_sorted))
selected_non_fraud = non_fraud_sorted[:n_non_fraud]

selected_nodes = fraud_nodes_list + selected_non_fraud
selected_nodes_set = set(selected_nodes)
print(f"Выбрано узлов: {len(selected_nodes)} (мошенников: {n_fraud}, обычных: {n_non_fraud})")
print(f"  Из них M-счетов: {sum(1 for n in selected_nodes if n.startswith('M'))}")

# ========== 6. Фильтруем рёбра ==========
filtered_edges = agg[(agg['nameOrig'].isin(selected_nodes_set)) & (agg['nameDest'].isin(selected_nodes_set))]
print(f"Рёбер после фильтрации: {len(filtered_edges)}")

if len(filtered_edges) < 100:
    print("Рёбер слишком мало. Увеличьте MAX_NODES или измените стратегию отбора.")
    # Попробуем взять больше узлов
    MAX_NODES = 70000
    n_non_fraud = min(MAX_NODES - n_fraud, len(non_fraud_sorted))
    selected_non_fraud = non_fraud_sorted[:n_non_fraud]
    selected_nodes = fraud_nodes_list + selected_non_fraud
    selected_nodes_set = set(selected_nodes)
    filtered_edges = agg[(agg['nameOrig'].isin(selected_nodes_set)) & (agg['nameDest'].isin(selected_nodes_set))]
    print(f"После увеличения: рёбер = {len(filtered_edges)}")

if len(filtered_edges) == 0:
    exit()

# ========== 7. Построение матрицы смежности ==========
node_to_idx = {node: i for i, node in enumerate(selected_nodes)}
n = len(selected_nodes)

rows, cols, weights = [], [], []
for _, row in filtered_edges.iterrows():
    u = node_to_idx[row['nameOrig']]
    v = node_to_idx[row['nameDest']]
    w = row['count']
    rows.append(u);
    cols.append(v);
    weights.append(w)
    rows.append(v);
    cols.append(u);
    weights.append(w)

A = csr_matrix((weights, (rows, cols)), shape=(n, n))
print(f"Матрица смежности {A.shape}, ненулевых: {A.nnz}")

# ========== 8. Метки узлов (теперь и мерчанты могут быть мошенниками) ==========
node_labels = np.array([1 if node in fraud_nodes_all else 0 for node in selected_nodes], dtype=int)
print(f"Мошеннических узлов в выборке: {node_labels.sum()}")
print(
    f"  Из них C-счетов: {sum(1 for i, node in enumerate(selected_nodes) if node.startswith('C') and node_labels[i] == 1)}")
print(
    f"  Из них M-счетов: {sum(1 for i, node in enumerate(selected_nodes) if node.startswith('M') and node_labels[i] == 1)}")

# ========== 9. Удаляем изолированные узлы ==========
degrees = np.array(A.sum(axis=1)).flatten()
non_isolated = degrees > 0
if not np.all(non_isolated):
    isolated_count = (~non_isolated).sum()
    print(f"Удаляем изолированные узлы: {isolated_count}")
    A = A[non_isolated][:, non_isolated]
    node_labels = node_labels[non_isolated]
    selected_nodes = [selected_nodes[i] for i in range(len(selected_nodes)) if non_isolated[i]]
    n = A.shape[0]
    degrees = degrees[non_isolated]
    print(f"Новый размер графа: {n} узлов")

if n < 10:
    print("Слишком мало узлов для спектрального анализа.")
    exit()

# ========== 10. Нормализованный лапласиан ==========
eps = 1e-10
d_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees + eps), 0)
D_inv_sqrt = diags(d_inv_sqrt)
I = diags(np.ones(n))
L_norm = I - D_inv_sqrt @ A @ D_inv_sqrt

# ========== 11. Собственные векторы ==========
k = min(20, n - 1)
print("Вычисляем наименьшие собственные векторы...")
try:
    vals_small, vecs_small = eigsh(L_norm, k=k, which='SM', tol=1e-4, maxiter=1000)
    print(f"Наименьшие собственные значения: {vals_small[:5]}")
except Exception as e:
    print(f"Ошибка при SM: {e}")
    vals_small, vecs_small = eigsh(L_norm, k=k, which='SA', tol=1e-4, maxiter=1000)

print("Вычисляем наибольшие собственные векторы...")
vals_large, vecs_large = eigsh(L_norm, k=k, which='LM', tol=1e-4, maxiter=1000)
print(f"Наибольшие собственные значения: {vals_large[:5]}")

# ========== 12. Аномальная энергия ==========
energy = np.sum(vecs_large ** 2, axis=1)
mean_e = np.mean(energy)
std_e = np.std(energy)
threshold = mean_e + 3 * std_e
anomaly_mask = energy > threshold

true_fraud = node_labels == 1
detected_fraud = anomaly_mask & true_fraud

recall = detected_fraud.sum() / true_fraud.sum() if true_fraud.sum() > 0 else 0
precision = detected_fraud.sum() / anomaly_mask.sum() if anomaly_mask.sum() > 0 else 0

print(f"\n=== РЕЗУЛЬТАТЫ ===")
print(f"Аномальных узлов: {anomaly_mask.sum()}")
print(f"Из них мошенников: {detected_fraud.sum()}")
print(f"Recall (полнота): {recall:.3f}")
print(f"Precision (точность): {precision:.3f}")

# ========== 13. Спектральная кластеризация ==========
if vecs_small.shape[1] > 1:
    X = vecs_small[:, 1:]
    # Стандартизация перед кластеризацией
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_clusters = min(20, X_scaled.shape[0] // 50)
    if n_clusters > 1:
        kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=1000)
        cluster_labels = kmeans.fit_predict(X_scaled)

        print("\nКластеры с высокой долей мошенников:")
        for c in range(n_clusters):
            mask = (cluster_labels == c)
            fraud_ratio = node_labels[mask].mean()
            if fraud_ratio > 0.05:
                print(f"  Кластер {c}: узлов={mask.sum()}, доля мошенников={fraud_ratio:.3f}")


# Вместо аномальной энергии используем кластерную принадлежность
# Если кластер имеет высокую долю мошенников, все узлы в нём помечаем как подозрительные

# После кластеризации
cluster_fraud_ratio = {}
for c in range(n_clusters):
    mask = (cluster_labels == c)
    cluster_fraud_ratio[c] = node_labels[mask].mean()

# Выбираем кластеры с высокой долей мошенников (порог, например, 0.5)
suspicious_clusters = [c for c, ratio in cluster_fraud_ratio.items() if ratio > 0.5]
suspicious_mask = np.isin(cluster_labels, suspicious_clusters)

# Оцениваем
detected_fraud = suspicious_mask & true_fraud
recall = detected_fraud.sum() / true_fraud.sum()
precision = detected_fraud.sum() / suspicious_mask.sum()

print(f"Метод кластерной принадлежности:")
print(f"  Подозрительных узлов: {suspicious_mask.sum()}")
print(f"  Из них мошенников: {detected_fraud.sum()}")
print(f"  Recall: {recall:.3f}")
print(f"  Precision: {precision:.3f}")



# ========== 14. Статистика по компонентам ==========
from scipy.sparse.csgraph import connected_components

n_components, labels_comp = connected_components(A, directed=False)
print(f"\nСвязных компонент: {n_components}")

# Статистика по компонентам с мошенниками
component_sizes = np.bincount(labels_comp)
fraud_by_component = {}
for i, label in enumerate(labels_comp):
    if node_labels[i] == 1:
        fraud_by_component[label] = fraud_by_component.get(label, 0) + 1

if fraud_by_component:
    print(f"\nКомпоненты, содержащие мошенников: {len(fraud_by_component)}")
    for comp in sorted(fraud_by_component, key=lambda x: fraud_by_component[x], reverse=True)[:5]:
        size = component_sizes[comp]
        fraud_cnt = fraud_by_component[comp]
        print(f"  Компонента {comp}: размер={size}, мошенников={fraud_cnt}, доля={fraud_cnt / size:.3f}")