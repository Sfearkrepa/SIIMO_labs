# Лабораторная работа № 4. Customer Personality Analysis

Кластеризация клиентов по доходу, расходам, давности последней покупки и числу покупок. Исходный CSV с табуляцией скачан со [страницы Customer Personality Analysis на Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis).

## Воспроизведение в Ubuntu

Из каталога проекта, с Python 3.12 и Docker Engine с Compose v2:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p state
python -m mlflow server --backend-store-uri sqlite:///state/mlflow.db \
  --artifacts-destination ./state/artifacts --host 127.0.0.1 --port 5001 --workers 1
```

В другом терминале активируйте окружение и выполните проверку двух готовых версий:

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
python -m src.release_demo --docker
```

Если Python запускается из Windows, а Docker установлен в Ubuntu WSL, добавьте `--wsl`. Демонстрация собирает оба образа, использует порт 18083 для ручных контейнеров, затем запускает финальную версию через Compose на порту 18082. Интерфейс MLflow доступен по адресу http://127.0.0.1:5001.

В архиве уже есть проведённые эксперименты, версии моделей и экспорт. Для повторного обучения перед проверкой выполните `python -m src.workflow train`. Повторный запуск в той же базе создаст новые версии. Для отдельного эксперимента задайте новые SQLite-файл и каталог артефактов. `data/split.json` содержит ID разбиения и SHA-256 исходного файла.

## Запросы API

| Поле | Значение |
|---|---|
| income | Годовой доход домохозяйства. Допускается JSON null. Ключ обязателен. |
| product_spend | Сумма расходов по шести продуктовым категориям из отчёта. |
| recency_days | Целое число дней с последней покупки. |
| purchase_count | Целая сумма числа покупок через сайт, каталог и магазины. |

В запросе передаются готовые агрегаты. Pipeline заполняет пропуск дохода медианой train, выполняет log1p для денежных признаков и стандартизацию. Сервис возвращает номер версии и ID кластеров в порядке объектов запроса. Идентификаторы действуют в рамках версии.

```bash
curl -fsS http://127.0.0.1:18082/health
curl -fsS http://127.0.0.1:18082/model
curl -sS -H 'Content-Type: application/json' \
  --data-binary @examples/request.json http://127.0.0.1:18082/predict
curl -i -H 'Content-Type: application/json' \
  --data-binary @examples/invalid.json http://127.0.0.1:18082/predict
docker compose -p personality-lab4 ps
docker compose -p personality-lab4 logs --tail=50 api
```

Swagger UI доступен по адресу http://127.0.0.1:18082/docs. Протокол сравнения ответов с локальным pipeline сохранён в `evidence/docker.json`. Для остановки сервиса выполните `docker compose -p personality-lab4 down`.
