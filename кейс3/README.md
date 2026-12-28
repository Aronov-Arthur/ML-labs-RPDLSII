# Кейс 3: Оптимизация гиперпараметров дифференциальной эволюцией (DE)

**Датасет:** Credit Card Fraud Detection (Kaggle)
**Задача:** бинарная классификация мошеннических транзакций

## Команды

```bash
# Оптимизация гиперпараметров LogisticRegression через DE
python de_optimizer.py --model lr --sample 5000 --iter 30 --output model.pkl

# Оптимизация RandomForest
python de_optimizer.py --model rf --sample 5000 --iter 30 --output model_rf.pkl

# С конфигом
python de_optimizer.py --config config.yaml

# Оценка модели
python evaluate.py --model model.pkl
```

## Структура
- `de_optimizer.py` — ядро DE + CLI
- `evaluate.py` — метрики + графики
- `config.yaml` — пример конфига
- `creditcard.csv` — скачивается автоматически

## Результат
- DE подбирает гиперпараметры (`C` для LR, `n_estimators`/`max_depth` для RF)
- Строится график сходимости
- Сравнение с GridSearch
- Итоговая модель сохраняется в `.pkl`