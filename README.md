# ДЗ 1

Предсказание стоимости аренды жилья с помощью машинного обучения.

Модель обучается на данных из S3. Для обучения используется Random Forest а обработка данных и модель объединены в Pipeline.

## Структура проекта

- `01_read_data.ipynb` - загрузка данных.
- `hw2_model.ipynb` - обучение модели.
- `hw3_pipline.ipynb` - Pipeline.
- `hw4_train.py` - обучение модели и запись в pkl.
- `api.py` - API для получения предсказаний.
- `Dockerfile` - сборка образа для обучения.
- `Dockerfile.api` - сборка образа для API.
- `compose.yaml` - запуск сервисов через Docker Compose.
- `requirements.txt` - зависимости проекта.

## Запуск

Для работы проекта необходим Docker Desktop и доступ к S3.

В корне проекта нужно создать файл `.env` и указать ключи доступа:

```env
ACCESS_KEY=your_access_key
KEY_ID=your_key_id
```

Запустить проект:

```bash
docker compose up --build
```

Сначала Docker запустит обучение модели и сохранит её в `models/model.pkl`. После этого автоматически запустится API.

## API

API доступно по адресу:

`http://localhost:8000`

Документация и возможность отправить тестовый запрос:

`http://localhost:8000/docs`

Для получения предсказания используется `POST /predict`. (Post -> Try it out)

API принимает характеристики жилья и возвращает предсказанную стоимость аренды.

Пример для вставки 

```
{
  "latitude": 40.7128,
  "longitude": -74.0060,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Midtown",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```
