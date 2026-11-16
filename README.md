# Neural Aquarium 0.3.0

Надстройка над 0.2.0 без замены Go Engine, CUDA worker и WebGL renderer.

## Новое в 0.3

- CPU/GPU/Auto переключатель. В `GPU` режиме ошибка CUDA останавливает поколение и не разрешает тихо перейти на CPU; `Auto` допускает fallback с `gpuReason`. В статус добавлены имя GPU и свободная/общая VRAM.
- SQLite-хранилище именованных конфигураций и пользовательских правил. SQLite вызывается только при CRUD, не в поколении.
- Три вида клеток: обычные (ID 0), нейтральные (ID 1), хищники (ID 2). Параметры видов находятся в `Config.Species`: цвет, описание, размножение, поглощение, FoodMask, EnergyGain и InitialPercent.
- Хищник выбирает добычу через `FoodMask`: bit 0 — обычные, bit 1 — нейтральные, bit 2 — хищники.
- Начальный режим `uniform` сохраняет прежнее поведение; `random` дополнительно разнообразит веса, память, энергию и распределение видов при воспроизводимом Seed; `uniform` оставляет все стартовые клетки обычным видом, как в 0.2.
- Пользовательский DSL компилируется при сохранении/активации и исполняется отдельным этапом только при `RuleEnabled=true`; исходник и версия активного правила также входят в checkpoint. Кнопка «Скрипты» открывает редактор прямо из верхней панели.
- Checkpoint v2 сохраняет SpeciesID; загрузчик принимает v1 и присваивает старым клеткам SpeciesID=0.
- Формат кадра NLF2: 3 байта на клетку (alive, energy, species). UI по-прежнему читает NLF1.
- Инспектор показывает логические размеры весов/памяти/структуры, объём GPU-копии и общие backing arrays. `len` — весов на клетку; `cap` показывает реальную ёмкость среза в общей плотной матрице (не отдельную аллокацию клетки). Общие объёмы backing arrays выводятся отдельно.

## Ограничение DSL

Это намеренно безопасный и небольшой язык формул, а не Python/JavaScript. Поддерживается:

```text
# Добавить энергию от соседей-нейтралов
when neighbor_species == 1: energy += 0.02
when neighbor_alive: energy += 0.001
```

Условия: `neighbor_alive`, `neighbor_species == 0..7`. Действие: `energy += число` в диапазоне -1..1. Проверяются четыре ортогональных соседа. Нет доступа к файловой системе, сети, произвольному коду или прямой записи весов. Это не исполняет произвольные `cell_top.weights[1]` выражения; такой язык потребовал бы более строгой модели sandbox и компилятора.

## SQLite

Путь по умолчанию: `./data/neural-aquarium.sqlite`; в контейнере `/data/neural-aquarium.sqlite`.

SQLite реализован через `python3` и стандартный модуль `sqlite3`, запускаемый только при операциях CRUD. Для нативного запуска нужен Python 3.10+; для контейнера Python 3 добавлен в runtime image. Это исключает SQLite из горячего цикла, но CRUD-команда запускает отдельный короткоживущий Python-процесс.

## Нативная установка на aidev

```bash
sudo apt update
sudo apt install -y golang-go python3 python3-venv python3-pip curl
cd ~/dev/go/neural-life
go test -race ./...
go vet ./...
mkdir -p data checkpoints
export LIFE_ADDR=:8080
export LIFE_WIDTH=512 LIFE_HEIGHT=512 LIFE_WORKERS=16
export LIFE_BACKEND=auto
export LIFE_GPU_URL=http://127.0.0.1:8091
export LIFE_DB_PATH=./data/neural-aquarium.sqlite
export LIFE_CHECKPOINT_DIR=./checkpoints
```

Сначала запустить CUDA worker (если установлен PyTorch CUDA environment):

```bash
cd ~/dev/go/neural-life/gpu-worker
python3 -m venv .venv
source .venv/bin/activate
# Установить CUDA-сборку PyTorch, совместимую с NVIDIA driver
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python server.py
```

Либо запустить оба процесса одним скриптом. Если в `.env` задан `LIFE_BACKEND=auto`, скрипт сохранит Auto; для строгого GPU режима укажи `LIFE_BACKEND=gpu` (тогда CPU fallback запрещён):

```bash
cd ~/dev/go/neural-life
chmod +x scripts/run-native-gpu.sh
./scripts/run-native-gpu.sh
```

Для отладки в GoLand: запусти `python3 gpu-worker/server.py` в отдельном терминале, затем создай Go Run Configuration с Package path `./cmd/life-engine`, Working directory `~/dev/go/neural-life` и environment variables `LIFE_ADDR=:8080`, `LIFE_BACKEND=gpu`, `LIFE_GPU_URL=http://127.0.0.1:8091`, `LIFE_DB_PATH=./data/neural-aquarium.sqlite`, `LIFE_CHECKPOINT_DIR=./checkpoints`. Теперь можно ставить breakpoints в Go Engine, а CUDA worker работает отдельно.

В другом терминале при обычном запуске:

```bash
cd ~/dev/go/neural-life
go run ./cmd/life-engine
```

UI: `http://192.168.6.22:8080`.

## K3s

На `aidev`:

```bash
cd ~/dev/go/neural-life
go test -race ./...
chmod +x scripts/build-load-deploy.sh
./scripts/build-load-deploy.sh
```

Открыть `http://192.168.6.22:30090`. SQLite и checkpoint используют существующий PVC `/data`.

## API

- `GET/POST /api/saved-configs` — список/создание/обновление конфигураций.
- `DELETE /api/saved-configs/{id}` — удалить.
- `POST /api/saved-configs/{id}/load` — загрузить.
- `GET/POST /api/rules` — список/сохранение правила (код компилируется для валидации).
- `DELETE /api/rules/{id}` — удалить.
- `POST /api/rules/activate` — `{ "code": "...", "enabled": true, "ruleId": 1 }`.
- `GET /api/species` — описания видов и численность.
- `GET /api/cells/{id}` — инспектор с оценкой памяти.
- `GET /api/frame` — NLF2; UI совместим с NLF1.

## Проверки

```bash
go test -race ./...
go vet ./...
```

CUDA нужно подтвердить на реальной RTX 3050 командой `nvidia-smi` и `/api/status`; эта среда не имеет физической NVIDIA GPU. GPU worker и существующий протокол 0.2 не переписывались.
