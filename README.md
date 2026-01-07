# Russian Wikipedia + Wikinews Dataset Builder

Создание HuggingFace датасета для LLM pretraining из дампов ruwiki и ruwikinews.

## Установка

```bash
cd /home/bethrezen/notevilai/datasets
pip install -r requirements.txt
```

## Использование

### Основной скрипт (с multiprocessing)

```bash
# Обработать оба дампа
python run.py

# Только Wikipedia
python run.py --wiki-only

# Только Wikinews  
python run.py --news-only

# Настройки
python run.py --workers 8 --min-length 512 --output-format parquet

# Загрузить на HuggingFace Hub
python run.py --push-to-hub username/ruwiki-pretrain
```

### Все опции

```
--wiki-dump PATH      Путь к дампу Wikipedia (default: dumps/ruwiki-latest-pages-articles.xml.bz2)
--news-dump PATH      Путь к дампу Wikinews (default: dumps/ruwikinews-latest-pages-articles.xml.bz2)
--output-dir DIR      Директория для выходных файлов (default: output)
--output-format       Формат: jsonl, parquet, hf (default: parquet)
--min-length N        Минимальная длина текста в байтах (default: 256)
--workers N           Количество процессов (default: CPU-1)
--no-multiprocessing  Отключить multiprocessing
--wiki-only           Только Wikipedia
--news-only           Только Wikinews
--push-to-hub REPO    Загрузить на HuggingFace Hub
```

### Streaming режим (для очень больших дампов)

```bash
python streaming_builder.py --output output/dataset.parquet --batch-size 10000
```

## Структура датасета

| Колонка | Тип | Описание |
|---------|-----|----------|
| `id` | string | ID статьи |
| `title` | string | Заголовок статьи |
| `url` | string | URL статьи |
| `text` | string | Очищенный текст (заголовок + дата для новостей + контент) |
| `news_date` | string | Дата новости (YYYY-MM-DD) или null |
| `source` | string | "wikipedia" или "wikinews" |

## Формат текста

### Wikipedia
```
Название статьи

Текст статьи...
```

### Wikinews
```
25 декабря 2025 года

Заголовок новости

Текст новости...
```

## Фильтрация

Автоматически исключаются:
- Служебные страницы (шаблоны, категории, порталы и т.д.)
- Перенаправления
- Страницы на удаление
- Страницы неоднозначности
- Статьи короче 256 байт (настраиваемо)

## Конфигурация

Редактируйте `config.py` для изменения:
- Минимальной/максимальной длины текста
- Паттернов исключения
- URL-ов
- Настроек multiprocessing

## Файлы

```
datasets/
├── config.py              # Конфигурация
├── text_cleaner.py        # Очистка wiki-разметки
├── xml_parser.py          # Парсер XML дампов
├── dataset_builder.py     # Основной билдер с multiprocessing
├── streaming_builder.py   # Streaming версия
├── run.py                 # Точка входа
├── requirements.txt       # Зависимости
└── dumps/                 # Дампы Wikipedia/Wikinews
    ├── ruwiki-latest-pages-articles.xml.bz2
    └── ruwikinews-latest-pages-articles.xml.bz2
```

## Пример использования датасета

```python
from datasets import load_dataset

# Загрузить локальный датасет
ds = load_dataset("parquet", data_files="output/dataset.parquet")

# Или с HuggingFace Hub
ds = load_dataset("username/ruwiki-pretrain")

# Использование
for example in ds["train"]:
    print(example["text"][:200])
    print("---")
```
