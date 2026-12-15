# ЛР1. Федеративне навчання на ESP32-S3

[Звіт із графіками (Word)](docs/lab1-report.docx) · [Відеозвіт](https://youtu.be/kwMWIJ3xcjw) · [Протокол і формат моделі](docs/interfaces.md)

Одна ESP32-S3 і три віртуальні клієнти навчали мережу 64 → 16 → 10 методом FedAvg. Після п’яти раундів модель правильно розпізнала 330 із 359 тестових зображень (91,92%). Для неоднорідного розподілу класів з α = 0,3 середня відстань повної варіації дорівнює 0,4084.

## Перевірка на ПК без плати

Відкрийте PowerShell у корені репозиторію. Потрібен Python 3.11 для Windows. Скрипт run5.py очікує середовище .venv у батьківському каталозі.

```powershell
python -m venv ..\.venv
$py = '..\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py code/host/test_lab1.py -v
& $py code/host/verify.py results/esp04
```

| Прогін | Учасники | Доказ |
|---|---|---|
| [esp04](results/esp04/) | ESP32-S3 і 3 віртуальні вузли | [Перевірки F1–F6](results/esp04/audit.txt) |
| [esp04_repeat](results/esp04_repeat/) | Повтор з тим самим seed | [Повторна перевірка](results/esp04_repeat/audit.txt) |
| [sim04](results/sim04/) | 4 віртуальні вузли | [Перевірки F1–F4](results/sim04/audit.txt) |
| [loss04](results/loss04/) | Відмова вузла 1 у раунді 2 | [Журнал помилки](results/loss04/failures.jsonl) |

[Лічильники](results/esp04/counters.jsonl) підтверджують по 5 FIT, SETW і GETW. За раунди плата отримала й відправила по 24 200 Б вагів. [Транскрипт USB](results/esp04/usb.log) містить службові рядки та ваги в base64. [Вимірювання](results/diagnostics04.txt) і [версії залежностей](results/versions.txt) збережено окремо.

## Збірка і робота з платою

Для компіляції потрібен Docker Desktop у режимі Linux. win.py викликає GNU Make через тимчасовий каталог для сумісності зі шляхами Windows. Команда flash змінює прошивку й записує data_0.bin на вибрану плату. Серійний монітор слід закрити через Ctrl+] до запуску Python-клієнта.

```powershell
& $py win.py image test build
& $py win.py flash PORT=COM5
& $py win.py monitor PORT=COM5
& $py code/host/board.py --port COM5 --diagnose
```

## Повторення експериментів

Кожен запуск потребує нового імені каталогу. Для змішаного запуску звірте port і device з відповіддю INFO у [конфігурації Flower](code/host/pyproject.toml). Сервер обнуляє лічильники перед першим раундом. Якщо відсутня обов’язкова плата, запуск зупиняється.

```powershell
& $py run5.py virtual sim_new
& $py run5.py mixed board_new
& $py run5.py failure loss_new
& $py code/host/verify.py results/board_new
```

Навчальні файли та тестовий набір містяться в [code/data](code/data/README.md). Прошивка й тести на ПК використовують спільне C-ядро з code/device.
