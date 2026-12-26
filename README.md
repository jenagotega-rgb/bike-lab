# Прогноз спроса на велосипеды по часам

Модель оценивает, сколько раз за час возьмут велосипед напрокат, с учётом даты, времени и погоды. Для первого прогноза в репозитории уже есть обученная модель и пример входных данных.

## Первый запуск

Понадобятся Git и Python 3.12. Если проект уже скачан, откройте его папку в терминале и переходите к шагу 2.

**1. Скачайте проект**

```bash
git clone https://github.com/jenagotega-rgb/bike-lab.git
cd bike-lab
```

**2. Создайте и активируйте окружение**

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux и macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**3. Установите зависимости и получите прогноз**

```bash
python -m pip install -r requirements.txt
python -m scripts.predict --features configs/example.json
```

Для [примера](configs/example.json) ожидаемый результат в поле `mean` равен `751.36`. Это примерно 751 прокат за час. Поля `lo95` и `hi95` показывают границы 95%-го прогнозного интервала.

## Повторный запуск

В новом терминале откройте папку проекта и активируйте окружение.

* В PowerShell выполните `.\.venv\Scripts\Activate.ps1`.
* В Linux или macOS выполните `source .venv/bin/activate`.

Для нового прогноза измените данные в [configs/example.json](configs/example.json) и запустите модель.

```bash
python -m scripts.predict --features configs/example.json
```

## Проверка всех 27 запусков

Для проверки на готовых весах выполните три команды. При первом запуске программа скачает данные. Для работы без сети заранее положите файл `hour.csv` из [архива UCI](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) в папку `data/`.

```bash
python -m src.data
python -m scripts.evaluate
python -m scripts.plots
```

Сводные метрики смотрите в [summary.csv](results/metrics/summary.csv) в строках с `group=test`. Графики появятся в [results/figures/](results/figures/).

## Обучение с нуля

**Обучение перезапишет веса в `checkpoints/` и журналы в `results/`.** Чтобы сохранить исходные результаты, запустите обучение в копии проекта.

```bash
python -m scripts.train
python -m scripts.evaluate
python -m scripts.plots
```

По умолчанию обучение идёт на CPU. Если для всех моделей уже подобраны скорости обучения, первую команду можно заменить одной из следующих.

| Задача | Команда |
| --- | --- |
| Обучить модели со скоростями из [selection.json](results/selection.json) | `python -m scripts.train --fixed` |
| Продолжить прерванное обучение с прежними настройками | `python -m scripts.train --fixed --resume` |
