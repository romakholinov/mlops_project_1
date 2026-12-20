# mlops_project_1

## 1. Цель проекта

Цель проекта — обучить модель на данных курса и получать предсказания через API. Для обучения и запуска API предусмотрены два отдельных Docker-контейнера.

## 2. Данные 

Датасет хранится в Яндекс Object Storage по адресу `s3://mlops26-course-bucket/prepared/listings.csv`.

## 3. Структура проекта

notebooks/01_training.ipynb - Подготовка данных, обучение модели и оценка на тестовой выборке
notebooks/02_pipeline.ipynb - Обучение единого sklearn Pipeline, сохранение в 'model.pkl' и проверка предсказаний после загрузки
'train.py', 'Dockerfile.train' - Чтение данных из S3 и обучение модели в контейнере
'api.py', 'Dockerfile.api' - Загрузка модели и обработка запросов через FastAPI
'requirements.txt', 'requirements-api.txt' - Зависимости для обучения и API
'compose.yaml' - Запуск train и api
'notebooks/03_mlflow.ipynb' - сравнение трех запусков случайного леса в MLflow.
'tests/' - четыре теста. Для запуска из корня проекта нужно выполнить 'python -m pip install -r requirements-test.txt', затем 'pytest'.
'.github/workflows/tests.yml' - автоматический запуск тестов.

## 4. Настройка доступа к S3

Для запуска нужен Docker Compose и ключи для доступа к датасету курса.

Нужно скопировать репозиторий:
    git clone https://github.com/romakholinov/mlops_project_1.git
    cd mlops_project_1

Затем создать .env и указать ключи:

    dotenv
    AWS_ACCESS_KEY_ID=<идентификатор ключа>
    AWS_SECRET_ACCESS_KEY=<секретный ключ>

## 5. Запуск обучения и пример предсказания

Из корня репозитория нужно выполнить:

    docker compose up --build

Сначала 'train' обучает модель, выводит тестовую MAE и сохраняет пайплайн в '/models/model.pkl' в 'models'. После завершения 'train' с кодом '0' запускается 'api'. Он загружает сохранённую модель один раз при старте.

Когда появится 'Application startup complete', перейдите на http://localhost:8000/docs. 


'POST /predict' принимает характеристики одного объявления и возвращает прогноз цены в единицах столбца 'price'.

bash
curl -sS -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 52.37,
    "longitude": 4.89,
    "accommodates": 2,
    "neighbourhood_cleansed": "Centrum-West",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'


Ответ при проверке — HTTP `200`:

json
{"prediction": 180.50078760715596}



