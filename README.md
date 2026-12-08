# SpectralMethod
Spectral and GNN fraud detection research

## Статья

- [PDF-версия статьи](Сравнение спектральных и пространственных методов графовой обработки транзакций.pdf)
- [Исходный текст в docx](Сравнение спектральных и пространственных методов графовой обработки транзакций.docx)

## СРАВНЕНИЕ СПЕКТРАЛЬНЫХ И ПРОСТРАНСТВЕННЫХ МЕТОДОВ ГРАФОВОЙ ОБРАБОТКИ ТРАНЗАКЦИЙ МЕЖДУ ФИЗИЧЕСКИМИ ЛИЦАМИ ДЛЯ ВЫЯВЛЕНИЯ АНОМАЛЬНЫХ ПАТТЕРНОВ

Аннотация. В статье рассматривается проблема обнаружения мошеннических операций в системах мобильных денежных переводов с использованием методов графового анализа. На примере синтетического датасета PaySim, содержащего 9,1 млн узлов и 12,7 млн рёбер, проведено сравнение спектрального подхода (анализ собственных векторов матрицы Лапласа) и пространственных подходов на основе графовых нейронных сетей (GCN, GraphSAGE). Цель работы – оценить сильные и слабые стороны каждого метода при решении задачи классификации клиентов по признаку вовлечённости в мошеннические схемы. Показано, что спектральный метод позволяет обнаруживать организованные мошеннические сообщества без использования размеченных данных, однако уступает графовым нейросетям в точности локального прогнозирования. Практическая значимость заключается в обосновании комбинированного подхода, сочетающего глобальный спектральный анализ и локальную нейросетевую классификацию. Результаты могут быть использованы при построении систем антифрода в финансовых организациях.

Ключевые слова: графовые нейронные сети, спектральная кластеризация, детекция мошенничества, мобильные денежные переводы, транзакции физических лиц, GraphSAGE, антифрод, матрица Лапласа, финансовый мониторинг, кибербезопасность.

## COMPARISON OF SPECTRAL AND SPATIAL METHODS OF GRAPH PROCESSING OF TRANSACTIONS BETWEEN INDIVIDUALS FOR DETECTING ABNORMAL PATTERNS


Annotation. The article addresses the problem of detecting fraudulent transactions in mobile money transfer systems using graph analysis methods. Using the synthetic PaySim dataset containing 9.1 million nodes and 12.7 million edges, we compare the spectral approach (analysis of eigenvectors of the Laplacian matrix) and spatial approaches based on graph neural networks (GCN, GraphSAGE). The aim is to evaluate the strengths and weaknesses of each method in classifying clients as fraudulent or legitimate. It is shown that the spectral method can detect organized fraudulent communities without labeled data but is inferior to graph neural networks in local prediction accuracy. The practical significance lies in justifying a combined approach that integrates global spectral analysis with local neural classification. The results can be used in developing fraud detection systems in financial organizations.

Keywords: graph neural networks, spectral clustering, fraud detection, mobile money transfers, individual transactions, GraphSAGE, anti-fraud, Laplacian matrix, financial monitoring, cybersecurity.


## Данные

Используется открытый датасет PaySim:
https://www.kaggle.com/datasets/ealaxi/paysim1

Скачайте `PS_20174392719_1491204439457_log.csv`.
