# ЛР2. Окремі процеси Flower 1.22.0

Усі команди запускати з кореня репозиторію в PowerShell. Використовується середовище ЛР1, прошивка 0.4 і початковий data_0.bin. Для першого запуску на новому ПК потрібні Python 3.11 та команди створення .venv з кореневого README. Запускайте лише одну федерацію за раз. Усі мережеві інтерфейси прив’язані до 127.0.0.1, без TLS. Закрийте монітор COM5.

## Перевірки та автоматичний запуск

```powershell
$py = '..\.venv\Scripts\python.exe'
& $py lab2/check.py
& $py code/host/board.py --port COM5
& $py lab2/start.py auto A A_new
& $py lab2/start.py auto B B_new
& $py lab2/start.py auto C C_new
& $py lab2/check.py A_new B_new C_new
```

Перша літера імені каталогу має відповідати режиму. Повторне використання імені заблоковано. A — лише плата. B — шлюз плати і три програмні вузли. C — чотири програмні вузли. D — від’єднання плати після раунду 3. Для іншого порту задайте `$env:LAB_COM='COM6'` у відповідних терміналах. Файли моделей і журнали зберігаються в lab2/results.

У режимі auto кожну роль запускає окремий дочірній процес. Для D в одному вікні виконайте `& $py lab2/start.py auto D D_new`. У другому слідкуйте за `Get-Content lab2/results/D_new/server.log -Wait` після появи файла. Коли створено global-3.bin, від’єднайте USB, припиніть читання журналу через Ctrl+C і в межах 180 секунд виконайте `..\.venv\Scripts\python.exe lab2/start.py continue D D_new`. Після завершення перевірте результат через `& $py lab2/check.py D_new`.

## Шість терміналів для відеозвіту

У кожному вікні виконайте один відповідний рядок. Відкрийте вікна в зазначеному порядку. В останньому вікні почніть прогін тільки після запуску вузлів. У разі повтору замініть D_video на нову назву.

```powershell
..\.venv\Scripts\python.exe lab2/start.py link D D_video
..\.venv\Scripts\python.exe lab2/start.py 0 D D_video
..\.venv\Scripts\python.exe lab2/start.py 1 D D_video
..\.venv\Scripts\python.exe lab2/start.py 2 D D_video
..\.venv\Scripts\python.exe lab2/start.py 3 D D_video
..\.venv\Scripts\python.exe lab2/start.py run D D_video
```

Коли у шостому вікні з’явиться «Round 3 finished», покажіть фізичне від’єднання USB та натисніть Enter в цьому самому вікні. Не зупиняйте SuperNode 0. Після раунду 10 закрийте чотири вузли та SuperLink через Ctrl+C. Відео має тривати 1–2 хв. Для B чи C замініть D на обраний режим і змініть назву. Для A пропустіть вузли 1–3.

## Які параметри змінюються

- Вузол отримує partition-id і backend, а також device-port або data-path через --node-config. Параметри локального навчання — спільні для всіх у [pyproject.toml](app/pyproject.toml).
- У Flower 1.22.0 для порту SuperNode застосовується --clientappio-api-address. Взаємодію з SuperLink визначає секція tool.flwr.federations.lab2.
- Перший раунд очікує min-nodes учасників. Наступні приймають доступні відповіді. Журнал failures.jsonl фіксує отримані помилки. За відсутності всіх оновлень сервер не створює фіктивної моделі.
- Після A і B скрипт окремо записує фінальну глобальну модель через SETW, перевіряє CRC і виконує EVAL. Точність на 30 локальних прикладах та результат на 359 глобальних прикладах вимірюються окремо.

