# Shared Recurrent Memory Transformer (SRMT) — модификация с синхронной и пространственной коммуникацией

Исследовательский форк **SRMT** (*Sagirova, Kuratov, Burtsev, [arXiv:2501.13200](https://arxiv.org/abs/2501.13200)*) для децентрализованного многоагентного планирования пути (PO-MAPF / Lifelong MAPF в POGEMA) с модификациями архитектуры коммуникации, складскими бенчмарками и инструментами каузальной диагностики.

---

## Ключевые архитектурные изменения относительно базового SRMT

### 1. Двухфазная синхронная коммуникация (`--sync_comm=true`)
В базовом SRMT агенты читают память напарников с лагом в **1 такт (`t - 1`)**, что мешает согласовывать разъезды в узких проходах при `collision_system="block_both"`.
- **Фаза 1 (`phase1_block`):** каждый агент прогоняет локальную последовательность `[agent_memory, history_seq, cur_obs]` через двунаправленный self-attention (`BidirectionalSelfAttention`, без causal-маски) и формирует вектор текущего намерения `intent_t` (`intent_ln` + `intent_proj` от склейки `[mem_tok, cur_obs]`).
- **Синхронный обмен (`_gather_global_memory`):** векторизованный сбор `intent_t` всех агентов команды на текущем шаге `t` по 64-битному ключу `(env_id, step)`.
- **Фаза 2 (`core_transformer`):** слои `GPT2Block` с `BidirectionalSelfAttention` + `CrossAttention` по свежим `intent_t` команды и защитной маской `active & present` (отсутствующие/неактивные слоты гарантированно маскируются).

### 2. Пространственная адресация в общей памяти (решение проблемы сопоставления)
В оригинальном SRMT глобальная память не имеет пространственной привязки (permutation-invariant «мешок» векторов), из-за чего на симметричных складах агенту сложно сопоставить видимого соседа в окне `9×9` со слотом памяти. Реализованы **два взаимоисключающих режима** (оба используют относительные координаты из `obs["radio_xy"]`):

- **Дискретная секторная адресация (`--include_sector_comm=true`, `--near_radius=3`):**
  - Каждому слоту команды назначается 1 из 10 обучаемых векторов `sector_embed`: 8 ближних направлений (`NW, N, NE, W, E, SW, S, SE` при расстоянии Чебышёва `≤ near_radius`), свой слот (`self`) и дальние агенты (`far`).
- **Непрерывное 2D RPE + пространственный Attention Bias (`--include_rpe_comm=true`):**
  - Убирает искусственный порог `near_radius`: для пары `(агент, сосед)` строится ограниченный 6D-вектор `[\tanh(\Delta x/4), \tanh(\Delta y/4), u_x, u_y, 1/(1+d_\infty), \mathbb{I}_{\text{self}}]`.
  - `rpe_embed` (MLP `6 → D → D`) формирует непрерывный пространственный эмбеддинг в `K/V`.
  - `rpe_attn_bias` (послойный MLP `6 → 32 → num_heads`, инициализирован нулями) добавляет обучаемый пространственный bias напрямую к логитам `CrossAttention` на каждом слое и каждой голове.

### 3. Дополнительные признаки энкодера и reward shaping (`srmt/preprocessing.py`, `ResnetEncoder`)
- `--include_action_feedback=true`: 7-мерный вектор (`one_hot(prev_action)` + флаги `was_blocked` и `did_move`), проецируется и суммируется с выходом ResNet.
- `--include_dist_to_goal=true`: 2-мерный вектор `[1/(1+dist), min(dist, 32)/32]` на базе статического BFS-расстояния (`ProgressReward`).
- Гибкий reward shaping для lifelong-складов: `--record_progress_reward`, `--blocked_move_penalty`, `--step_penalty`, `--teammate_finish_bonus`, динамическая стоимость A\* (`--use_dynamic_cost`, `--reset_dynamic_cost`).

### 4. Исправления батчинга и BPTT в форке `sample-factory-srmt`
Зафиксировано в [srmt_env_export.yml](srmt_env_export.yml) (`sample-factory-srmt@ce047b30`):
- **Монотонный `total_step`** вместо сбрасываемого `rollout_step` — устраняет коллизии между разными роллаутами одной среды при группировке команды в `_prepare_batch` и мини-батчах.
- **Синхронный по времени BPTT** в `learner.py` (прямой reshape `(num_chunks, mem_recurrence)` + пошаговая маска сброса памяти вместо `PackedSequence`) — агенты одной среды не разъезжаются по `fwd_step` при асимметричных `done`.
- **Командно-безопасный батчинг** (`batch_size % (num_agents * rollout) == 0`, при `--shuffle_minibatches=true` перемешиваются целые блоки команд).

### 5. Карты, инференс и инструменты диагностики
- **Складские и bottleneck-карты:** [env/warehouse.yaml](env/warehouse.yaml) (22 карты `warehouse8-*`: 2-route, pocket-aisle, ring-bridge, deep-racks вертикальные/горизонтальные, long-racks, double-cross, single-corridor 6/10), [env/bottlenecks-9-330-variants.yaml](env/bottlenecks-9-330-variants.yaml), [env/bottlenecks-yield.yaml](env/bottlenecks-yield.yaml).
- **Инференс и CLI:** поддержка вложенных CLI-переопределений при `resume` (`train.py`, `srmt/training_utils.py`), детерминированный режим и масштабирование по числу агентов (`example.py --deterministic --num_agents 16`).
- **Скрипты диагностики и абляций:**
  - `diag_sector.py` — оценка `avg_throughput` против ghost upper bound + контрфактуальные пробы (`near_to_far`, `sector_swap`, `intent_swap`).
  - `probe_attn.py` — разбор весов `CrossAttention` и покадровый анализ длиннейшего парного конфликта.
  - `eval_memory_ablation.py` — сравнение прогонов с включённым и выключенным общением.
  - `eval_checkpoints.py` — пакетная оценка чекпоинтов.

---

## Установка

```bash
conda env create -f srmt_env_export.yml
conda activate srmt_env
```

---

## Примеры запуска

### Обучение на складах (`warehouse8-*`, 8 агентов, `sync_comm` + `2D RPE`)
```bash
python train.py \
  --env=PogemaBtlnck-v0 \
  --experiment=srmt_rpe_8_agents_blended \
  --restart_behavior=resume \
  --seed=42 \
  --num_agents=8 \
  --map_name="^warehouse8-.+$" \
  --on_target=restart \
  --max_episode_steps=256 \
  --gamma=0.99 \
  --attn_core=true --core_memory=true --use_global_memory=true --use_rnn=false \
  --num_transformer_layers=2 --network_input_radius=4 \
  --include_action_feedback=true --include_dist_to_goal=true \
  --include_sector_comm=false --include_rpe_comm=true --sync_comm=true \
  --num_filters=32 --hidden_size=128 --core_hidden_size=128 --rnn_size=128 \
  --rollout=32 --recurrence=16 --mem_recurrence=16 \
  --batch_size=1024 --num_batches_per_epoch=4 --num_epochs=2 --shuffle_minibatches=true \
  --lr_schedule=constant --learning_rate=0.00025 --exploration_loss_coeff=0.005 \
  --record_progress_reward=true --alpha=0.5 --target_reward=true --positive_reward=true \
  --const_reward=false --use_dynamic_cost=true --reset_dynamic_cost=true \
  --intrinsic_target_reward=0.015 --step_penalty=-0.005 \
  --blocked_move_penalty=0.02 --teammate_finish_bonus=0.05 \
  --stats_avg=100 --save_best_metric=avg_throughput
```
*(Для дискретного секторного варианта замените `--include_rpe_comm=false --include_sector_comm=true --near_radius=3`.)*

### Инференс и диагностика
```bash
python example.py --ckpt=srmt_rpe_8_agents_blended --map_name=warehouse8-deep-racks-3x3 --num_agents=16 --deterministic
python diag_sector.py --exp_dir=experiments/srmt_new_comm_architecture_8_agents_blended
python probe_attn.py --ckpt=experiments/srmt_new_comm_architecture_8_agents_blended/checkpoint_p0/best_*.pth
```

---

## Основа и цитирование

Исходная архитектура SRMT:
```bibtex
@misc{sagirova2025srmtsharedmemorymultiagent,
      title={SRMT: Shared Memory for Multi-agent Lifelong Pathfinding},
      author={Alsu Sagirova and Yuri Kuratov and Mikhail Burtsev},
      year={2025},
      eprint={2501.13200},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2501.13200},
}
```
Репозиторий вдохновлён [Learn to Follow](https://github.com/AIRI-Institute/learn-to-follow).
