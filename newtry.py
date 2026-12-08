import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from collections import defaultdict, Counter
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("АНАЛИЗ ПОЛНОГО ГРАФА (БЕЗ ПОДВЫБОРКИ)")
print("=" * 70)

# ========== 1. Загрузка ==========
df = pd.read_csv('PS_20174392719_1491204439457_log.csv')
print(f"Всего транзакций: {len(df)}")

# ========== 2. Мошеннические узлы ==========
fraud_transactions = df[df['isFraud'] == 1]
fraud_senders = set(fraud_transactions['nameOrig'].unique())
fraud_receivers = set(fraud_transactions['nameDest'].unique())
fraud_nodes_all = fraud_senders.union(fraud_receivers)
print(f"Мошеннических узлов: {len(fraud_nodes_all)}")

# ========== 3. Агрегация (сохраняем ВСЕ связи) ==========
print("\nАгрегация транзакций (сохраняем все связи)...")
agg = df.groupby(['nameOrig', 'nameDest']).size().reset_index(name='count')
print(f"Уникальных рёбер: {len(agg)}")

# ========== 4. Построение разреженной матрицы (полный граф) ==========
print("\nПостроение разреженной матрицы смежности...")
all_nodes = set(agg['nameOrig']).union(set(agg['nameDest']))
node_list = list(all_nodes)
node_to_idx = {node: i for i, node in enumerate(node_list)}
n = len(node_list)
print(f"Всего узлов: {n:,}")

# Строим разреженную матрицу
rows, cols, data = [], [], []
for _, row in agg.iterrows():
    u = node_to_idx[row['nameOrig']]
    v = node_to_idx[row['nameDest']]
    w = row['count']
    rows.append(u)
    cols.append(v)
    data.append(w)
    # Неориентированный граф
    rows.append(v)
    cols.append(u)
    data.append(w)

A = csr_matrix((data, (rows, cols)), shape=(n, n))
print(f"Матрица: {A.shape[0]:,}×{A.shape[1]:,}, ненулевых: {A.nnz:,}")

# ========== 5. Анализ связных компонент ==========
print("\nВычисление связных компонент (это займёт некоторое время)...")
n_components, labels = connected_components(A, directed=False)
print(f"Связных компонент: {n_components:,}")

# Статистика по компонентам
component_sizes = np.bincount(labels)
print(f"\nСтатистика размеров компонент:")
print(f"  Максимальный размер: {component_sizes.max():,}")
print(f"  Компонент размера 1 (изолированные узлы): {(component_sizes == 1).sum():,}")
print(f"  Компонент размера 2: {(component_sizes == 2).sum():,}")
print(f"  Компонент размера 3: {(component_sizes == 3).sum():,}")
print(f"  Компонент размера 4-10: {((component_sizes >= 4) & (component_sizes <= 10)).sum():,}")
print(f"  Компонент размера >10: {(component_sizes > 10).sum():,}")

# ========== 6. Распределение мошенников по компонентам ==========
print("\nАнализ распределения мошенников...")
node_labels = np.array([1 if node in fraud_nodes_all else 0 for node in node_list])

fraud_by_component = defaultdict(int)
size_by_component = defaultdict(int)
for i, comp in enumerate(labels):
    size_by_component[comp] += 1
    if node_labels[i] == 1:
        fraud_by_component[comp] += 1

components_with_fraud = [comp for comp in fraud_by_component if fraud_by_component[comp] > 0]
print(f"\nКомпонент, содержащих мошенников: {len(components_with_fraud):,}")
print(
    f"  Из них компонент с 100% мошенников: {sum(1 for comp in components_with_fraud if fraud_by_component[comp] == size_by_component[comp]):,}")

# ========== 7. Анализ типов мошеннических структур ==========
print("\n" + "=" * 70)
print("ТИПЫ МОШЕННИЧЕСКИХ СТРУКТУР")
print("=" * 70)

# Компоненты разного размера, содержащие мошенников
fraud_component_stats = []
for comp in components_with_fraud:
    fraud_component_stats.append({
        'component': comp,
        'size': size_by_component[comp],
        'fraud_count': fraud_by_component[comp],
        'fraud_ratio': fraud_by_component[comp] / size_by_component[comp],
        'legit_count': size_by_component[comp] - fraud_by_component[comp]
    })

fraud_component_stats.sort(key=lambda x: x['size'], reverse=True)

print("\nКомпоненты, содержащие мошенников (по размеру):")
print(f"  Компонент размером 1 (только мошенник): {sum(1 for s in fraud_component_stats if s['size'] == 1)}")
print(f"  Компонент размером 2: {sum(1 for s in fraud_component_stats if s['size'] == 2)}")
print(f"  Компонент размером 3: {sum(1 for s in fraud_component_stats if s['size'] == 3)}")
print(f"  Компонент размером 4-10: {sum(1 for s in fraud_component_stats if 4 <= s['size'] <= 10)}")
print(f"  Компонент размером >10: {sum(1 for s in fraud_component_stats if s['size'] > 10)}")

# ========== 8. Анализ "смешанных" компонент (мошенники + обычные) ==========
mixed_components = [s for s in fraud_component_stats if 0 < s['fraud_ratio'] < 1]
print(f"\nСмешанные компоненты (содержат и мошенников, и обычных узлов): {len(mixed_components)}")
if mixed_components:
    print("  Примеры смешанных компонент:")
    for s in mixed_components[:5]:
        print(
            f"    Размер={s['size']}, мошенников={s['fraud_count']}, обычных={s['legit_count']}, доля мошенников={s['fraud_ratio']:.3f}")

# ========== 9. Ключевой вывод: можно ли спектральным методом выделить мошенников? ==========
print("\n" + "=" * 70)
print("ВЫВОДЫ ПО СТРУКТУРЕ ПОЛНОГО ГРАФА")
print("=" * 70)

# Считаем, сколько мошенников находится в компонентах, где есть хотя бы один обычный узел
fraud_in_mixed = sum(s['fraud_count'] for s in mixed_components)
total_fraud = len(fraud_nodes_all)
fraud_in_pure = total_fraud - fraud_in_mixed

print(f"\nРаспределение мошенников:")
print(f"  В компонентах, состоящих ТОЛЬКО из мошенников: {fraud_in_pure:,} ({100 * fraud_in_pure / total_fraud:.1f}%)")
print(f"  В смешанных компонентах (есть обычные узлы): {fraud_in_mixed:,} ({100 * fraud_in_mixed / total_fraud:.1f}%)")

# Анализ смешанных компонент
if mixed_components:
    print(f"\nАнализ смешанных компонент ({len(mixed_components)} шт.):")
    total_legit_in_mixed = sum(s['legit_count'] for s in mixed_components)
    print(f"  Всего обычных узлов в смешанных компонентах: {total_legit_in_mixed:,}")
    print(f"  Средний размер смешанной компоненты: {np.mean([s['size'] for s in mixed_components]):.1f}")
    print(
        f"  Средняя доля мошенников в смешанной компоненте: {np.mean([s['fraud_ratio'] for s in mixed_components]):.3f}")

print("\n" + "=" * 70)
print("ОБЪЕКТИВНЫЙ ВЫВОД")
print("=" * 70)
print(f"""
1. Полный граф содержит {n_components:,} связных компонент.
2. Мошенники распределены по {len(components_with_fraud):,} компонентам.
3. {fraud_in_pure:,} мошенников ({100 * fraud_in_pure / total_fraud:.1f}%) находятся в компонентах, 
   состоящих ТОЛЬКО из мошенников.
4. {fraud_in_mixed:,} мошенников ({100 * fraud_in_mixed / total_fraud:.1f}%) находятся в смешанных 
   компонентах, где присутствуют обычные узлы.

Это означает, что:
- Для {100 * fraud_in_pure / total_fraud:.1f}% мошенников задача тривиальна: 
  спектральный метод выделит всю компоненту, и классификация будет идеальной.
- Для {100 * fraud_in_mixed / total_fraud:.1f}% мошенников задача нетривиальна: 
  нужно различать мошенников и обычных узлов внутри одной компоненты.

ЧЕСТНОЕ СРАВНЕНИЕ методов должно оценивать их способность работать 
именно со смешанными компонентами, где есть оба класса узлов.
""")