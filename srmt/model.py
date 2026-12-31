import math
from collections import defaultdict, deque
from typing import Literal

import torch
from pydantic import BaseModel
from sample_factory.model.encoder import Encoder
from sample_factory.model.core import ModelCore
from sample_factory.utils.typing import Config, ObsSpace
from sample_factory.algo.utils.torch_utils import calc_num_elements

from sample_factory.utils.utils import log

from transformers import GPT2Config  # , BertLayer, BertConfig
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
from torch import nn as nn


class EncoderConfig(BaseModel):
    """
    Configuration for an encoder.

    Args:
        extra_fc_layers (int): Number of extra fully connected (fc) layers. Default is 0.
        num_filters (int): Number of filters. Default is 64.
        num_res_blocks (int): Number of residual blocks. Default is 1.
        activation_func (Literal['ReLU', 'ELU']): Activation function to use. Default is 'ReLU'.
        hidden_size (int): Hidden size for extra fc layers. Default is 128.
    """

    extra_fc_layers: int = 0
    num_filters: int = 64
    num_res_blocks: int = 1
    activation_func: Literal["ReLU", "ELU", "Mish"] = "ReLU"
    hidden_size: int = 128
    # mem: bool = False


def activation_func(cfg: EncoderConfig) -> nn.Module:
    """
    Returns an instance of nn.Module representing the activation function specified in the configuration.

    Args:
        cfg (EncoderConfig): Encoder configuration.

    Returns:
        nn.Module: Instance of nn.Module representing the activation function.

    Raises:
        Exception: If the activation function specified in the configuration is unknown.
    """
    if cfg.activation_func == "ELU":
        return nn.ELU(inplace=True)
    elif cfg.activation_func == "ReLU":
        return nn.ReLU(inplace=True)
    elif cfg.activation_func == "Mish":
        return nn.Mish(inplace=True)
    else:
        raise Exception("Unknown activation_func")


class ResBlock(nn.Module):
    """
    Residual block in the encoder.

    Args:
        cfg (EncoderConfig): Encoder configuration.
        input_ch (int): Input channel size.
        output_ch (int): Output channel size.
    """

    def __init__(self, cfg: EncoderConfig, input_ch, output_ch):
        super().__init__()

        layers = [
            activation_func(cfg),
            nn.Conv2d(input_ch, output_ch, kernel_size=3, stride=1, padding=1),
            activation_func(cfg),
            nn.Conv2d(output_ch, output_ch, kernel_size=3, stride=1, padding=1),
        ]

        self.res_block_core = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.res_block_core(x)
        out = out + identity
        return out


class ResnetEncoder(Encoder):
    """
    ResNet-based encoder.

    Args:
        cfg (Config): Configuration.
        obs_space (ObsSpace): Observation space.
    """

    def __init__(self, cfg: Config, obs_space: ObsSpace):
        super().__init__(cfg)
        self.encoder_cfg: EncoderConfig = EncoderConfig(**cfg.encoder)

        input_ch = obs_space["obs"].shape[0]
        # print(f"curr_input_channels = {input_ch}, {obs_space['obs'].shape}")
        resnet_conf = [[self.encoder_cfg.num_filters, self.encoder_cfg.num_res_blocks]]
        curr_input_channels = input_ch
        layers = []

        for out_channels, res_blocks in resnet_conf:
            layers.extend(
                [
                    nn.Conv2d(
                        curr_input_channels,
                        out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                    )
                ]
            )
            layers.extend(
                [
                    ResBlock(self.encoder_cfg, out_channels, out_channels)
                    for _ in range(res_blocks)
                ]
            )
            curr_input_channels = out_channels

        layers.append(activation_func(self.encoder_cfg))
        self.conv_head = nn.Sequential(*layers)
        print(f"obs_space['obs'].shape {obs_space['obs'].shape}")
        self.conv_head_out_size = calc_num_elements(
            self.conv_head, obs_space["obs"].shape
        )
        self.encoder_out_size = self.conv_head_out_size

        if self.encoder_cfg.extra_fc_layers:
            self.extra_linear = nn.Sequential(
                nn.Linear(self.encoder_out_size, self.encoder_cfg.hidden_size),
                activation_func(self.encoder_cfg),
            )
            self.encoder_out_size = self.encoder_cfg.hidden_size
        """
        self.mem_head = None
        self.mem_out_size = None
        if self.encoder_cfg.mem:
            # takes obstacles cahnnel from observation
            self.mem_head = nn.Sequential(
                nn.Linear(self.encoder_out_size, self.encoder_cfg.hidden_size),
                activation_func(self.encoder_cfg),
            )
            self.mem_out_size = self.encoder_cfg.hidden_size
        """
        log.debug("Convolutional layer output size: %r", self.conv_head_out_size)
        self.use_action_feedback = (
                    hasattr(obs_space, "spaces") and "action_feedback" in obs_space.spaces
                )
        if self.use_action_feedback:
            fb_dim = obs_space["action_feedback"].shape[0]
            self.feedback_proj = nn.Linear(fb_dim, self.encoder_out_size)
        self.use_goal_dist = (
            hasattr(obs_space, "spaces") and "goal_dist" in obs_space.spaces
        )
        if self.use_goal_dist:
            self.goal_dist_proj = nn.Linear(
                obs_space["goal_dist"].shape[0], self.encoder_out_size
            )

        self.use_sector_comm = (
            hasattr(obs_space, "spaces") and "radio_xy" in obs_space.spaces
        )
        self.radio_xy_dim = obs_space["radio_xy"].shape[0] if self.use_sector_comm else 0
        self.use_sub_env_id = (
            hasattr(obs_space, "spaces") and "sub_env_id" in obs_space.spaces
        )
        self.sub_env_id_dim = (
            obs_space["sub_env_id"].shape[0] if self.use_sub_env_id else 0
        )

        prepro = getattr(cfg, "preprocessing", {}) or {}
        expected_sector = (
            prepro.get("include_sector_comm", False)
            if isinstance(prepro, dict)
            else getattr(prepro, "include_sector_comm", False)
        )
        if expected_sector and not self.use_sector_comm:
            raise RuntimeError(
                "include_sector_comm=True, но 'radio_xy' нет в obs_space!"
            )
        # log.debug('Mem layer output size: %r', self.mem_out_size)

    def get_out_size(self) -> int:
        return self.encoder_out_size + self.radio_xy_dim + self.sub_env_id_dim

    def forward(self, obs_dict):
        # print(f"resnet obs {x['obs'].shape}")
        x = obs_dict["obs"]
        x = self.conv_head(x)
        # print(f"conv {x.shape}")
        x = x.contiguous().view(-1, self.conv_head_out_size)
        # print(f"flatten {x.shape}")
        """
        mem = None
        if self.encoder_cfg.mem:
            mem = self.mem_linear(x)
        """
        if self.encoder_cfg.extra_fc_layers:
            x = self.extra_linear(x)
        """
        if self.encoder_cfg.mem:
            return (x, mem)
        else:
        """
        if self.use_action_feedback:
            x = x + self.feedback_proj(obs_dict["action_feedback"])

        if self.use_goal_dist:
            x = x + self.goal_dist_proj(obs_dict["goal_dist"])
        if self.use_sector_comm:
            x = torch.cat([x, obs_dict["radio_xy"]], dim=-1)
        if self.use_sub_env_id:
            x = torch.cat([x, obs_dict["sub_env_id"]], dim=-1)
        # print(f"encoder out {x.shape}")
        return x


# this class largely follows the official sonnet implementation
# https://github.com/deepmind/sonnet/blob/master/sonnet/python/modules/relational_memory.py


class CoreConfig(BaseModel):
    """
    Configuration for an encoder.

    """

    num_attention_heads: int = 8
    core_hidden_size: int = 512
    max_position_embeddings: int = 16384
    add_cross_attention: bool = True
    attn_pdrop: float = 0.0
    resid_pdrop: float = 0.0
    sync_comm: bool = False
    far_sector_pool: bool = False
    history_len: int = -1




class BidirectionalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.hidden_size,
            config.num_attention_heads,
            dropout=config.attn_pdrop,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, **_unused_kwargs):
        attended, _ = self.attention(
            hidden_states, hidden_states, hidden_states, need_weights=False
        )
        return self.dropout(attended), None


class TransformerCore(ModelCore):
    def __init__(self, cfg: Config, input_size: int):
        super().__init__(cfg)
        target_num_agents = cfg.environment.get("target_num_agents")
        self.num_agents = (
            int(target_num_agents)
            if target_num_agents is not None
            else cfg.environment["grid_config"]["num_agents"]
        )
        core_cfg_copy = cfg.core.copy()
        self.core_cfg: CoreConfig = CoreConfig(**cfg.core)
        self.use_memory = cfg.core_memory
        self.relational_rnn = cfg.relational_rnn
        self.rate_memory = cfg.rate_memory
        self.use_global_memory = cfg.use_global_memory
        self.mem_recurrence = bool(cfg.mem_recurrence != -1)
        self.layer_size = self.core_cfg.core_hidden_size


        if self.mem_recurrence:
            initial_hidden_values = (
                torch.randn(self.layer_size) * 0.1
            )  # torch.normal(0, 1, size=(self.layer_size,)) #
            self.initial_agent_memory = torch.nn.Parameter(
                initial_hidden_values, requires_grad=True
            )
            self.register_parameter(
                param=self.initial_agent_memory, name="initial_agent_memory"
            )
        else:
            self.initial_agent_memory = None

        # for T-Mazes
        """
        # Self-attention: inp and state attend to each other
        self.attention = torch.nn.MultiheadAttention(
            embed_dim=self.layer_size, 
            num_heads=4,  # cfg.core['num_attention_heads'],
            batch_first=True
        )
        if self.use_global_memory:
            self.cross_attention = torch.nn.MultiheadAttention(
                embed_dim=self.layer_size, 
                num_heads=4,  # cfg.core['num_attention_heads'],
                batch_first=True
            )
        self.mask = torch.nn.Transformer().generate_square_subsequent_mask(cfg.rollout + 3)# 
        """

        self.sync_comm = self.core_cfg.sync_comm
        self.far_sector_pool = self.core_cfg.far_sector_pool
        self.history_len = self.core_cfg.history_len
        if self.history_len is not None and self.history_len < -1:
            raise ValueError(
                f"history_len должен быть -1 (полный буфер) или >= 0, получено: {self.history_len}"
            )

        # Перед созданием GPT2Config обязательно убираем custom параметры
        core_cfg_copy.pop("sync_comm", None)
        core_cfg_copy.pop("far_sector_pool", None)
        core_cfg_copy.pop("history_len", None)
        core_cfg_copy["hidden_size"] = core_cfg_copy.pop("core_hidden_size")
        core_cfg_copy["attn_pdrop"] = self.core_cfg.attn_pdrop
        core_cfg_copy["resid_pdrop"] = self.core_cfg.resid_pdrop

        if self.sync_comm:
            phase1_cfg_copy = core_cfg_copy.copy()
            phase1_cfg_copy["add_cross_attention"] = False
            phase1_config = GPT2Config(**phase1_cfg_copy)
            self.phase1_block = GPT2Block(phase1_config, layer_idx=0)
            self.phase1_block.attn = BidirectionalSelfAttention(phase1_config)
            self.intent_ln = nn.LayerNorm(self.layer_size * 2)
            self.intent_proj = nn.Linear(self.layer_size * 2, self.layer_size)
        else:
            self.phase1_block = None

        block_config = GPT2Config(**core_cfg_copy)
        self.core_transformer = nn.ModuleList(
            [
                GPT2Block(block_config, layer_idx=i)
                for i in range(cfg.num_transformer_layers)
            ]
        )
        for block in self.core_transformer:
            block.attn = BidirectionalSelfAttention(block_config)

        self.wpe = nn.Embedding(
            core_cfg_copy["max_position_embeddings"], self.layer_size
        )

        self.out_proj = torch.nn.Linear(self.layer_size, self.layer_size)
        self.state_proj = torch.nn.Linear(self.layer_size, self.layer_size)
        self.ln_f = nn.LayerNorm(self.layer_size, eps=1e-5)
        prepro = getattr(cfg, "preprocessing", {}) or {}
        if isinstance(prepro, dict):
            self.use_sector_comm = bool(prepro.get("include_sector_comm", False))
            self.near_radius = int(prepro.get("near_radius", 3))
            self.sector_rings = int(prepro.get("sector_rings", 1))
        else:
            self.use_sector_comm = bool(getattr(prepro, "include_sector_comm", False))
            self.near_radius = int(getattr(prepro, "near_radius", 3))
            self.sector_rings = int(getattr(prepro, "sector_rings", 1))

        if self.sector_rings not in (1, 2):
            raise ValueError(f"sector_rings должен быть 1 или 2, получено: {self.sector_rings}")
        if self.far_sector_pool and not self.use_sector_comm:
            raise ValueError(
                "far_sector_pool=True требует preprocessing.include_sector_comm=True"
            )

        self.radio_xy_dim = 2 if self.use_sector_comm else 0
        enc_cfg = getattr(cfg, "encoder", {}) or {}
        if not isinstance(enc_cfg, dict):
            enc_cfg = vars(enc_cfg)
        rem_dim = input_size - self.radio_xy_dim
        if enc_cfg.get("extra_fc_layers", 0):
            expected_enc_out = int(enc_cfg["hidden_size"])
            self.sub_env_id_dim = 1 if rem_dim == expected_enc_out + 1 else 0
        else:
            num_filters = int(enc_cfg.get("num_filters", 32))
            self.sub_env_id_dim = 1 if (num_filters > 1 and rem_dim % num_filters == 1) else 0
        obs_input_size = rem_dim - self.sub_env_id_dim

        self.in_proj = (
            nn.Identity()
            if obs_input_size == self.layer_size
            else nn.Linear(obs_input_size, self.layer_size)
        )

        # 2. Маркеры принадлежности в Shared Memory
        self.mem_ln = nn.LayerNorm(self.layer_size)
        if self.use_sector_comm:
            # sector_rings=1 (10 тегов): 0..8 направления (4=self), 9=far
            # sector_rings=2 (18 тегов): 0..8 в упор d==1 (4=self), 9=far, 10..17 кольцо 2<=d<=near_radius
            num_sector_tokens = 18 if self.sector_rings == 2 else 10
            self.sector_embed = nn.Embedding(num_sector_tokens, self.layer_size)
            nn.init.normal_(self.sector_embed.weight, std=0.2)
            if self.far_sector_pool:
                # 8 равноугольных (45°) дальних пулов (d > near_radius) + кодирование плотности log1p(count)
                self.far_sector_embed = nn.Embedding(8, self.layer_size)
                nn.init.normal_(self.far_sector_embed.weight, std=0.2)
                self.far_count_proj = nn.Linear(1, self.layer_size)
                nn.init.normal_(self.far_count_proj.weight, std=0.05)
                nn.init.zeros_(self.far_count_proj.bias)
        else:
            self.self_embed = nn.Parameter(torch.randn(1, 1, self.layer_size) * 0.2)
            self.other_embed = nn.Parameter(torch.randn(1, 1, self.layer_size) * 0.2)
        self.mem_token_embed = nn.Parameter(torch.randn(1, 1, self.layer_size) * 0.02)

    def get_out_size(self) -> int:
        return self.core_cfg.core_hidden_size

    def _gather_global_memory(
        self,
        state: torch.Tensor,
        metadata: torch.Tensor,
        global_state_indices: torch.Tensor = None,
        num_agents: int | None = None,
    ):
        """
        Векторизованный сбор Shared Memory напарников по команде.
        state: (B, layer_size)
        metadata: (B, >=3) -> [env_id, agent_id, step, active_0, active_1, ...]
        """
        B = state.size(0)
        device = state.device
        num_agents = self.num_agents if num_agents is None else num_agents

        # Буфер состояния с фиктивным нулевым вектором на позиции B для неактивных/паддинг слотов
        # state_padded: (B + 1, layer_size)
        pad_idx = B
        state_padded = torch.cat([state, state.new_zeros(1, self.layer_size)], dim=0)

        # Если индексы уже закэшированы, собираем всё за 1 операцию индексации:
        if global_state_indices is not None:
            # Защита от выхода за границы
            safe_indices = torch.clamp(global_state_indices, 0, pad_idx)
            global_memory_batch = state_padded[safe_indices]
            return global_memory_batch, global_state_indices

        # Если метаданных нет (например, одиночный тест или фиктивный прогон)
        if metadata is None or metadata.numel() == 0:
            dummy_indices = torch.full(
                (B, num_agents), pad_idx, dtype=torch.long, device=device
            )
            global_memory_batch = state_padded[dummy_indices]
            return global_memory_batch, dummy_indices

        env_ids = metadata[:, 0].long()
        agent_ids = metadata[:, 1].long()
        steps = metadata[:, 2].long()

        # Валидность строки: исключаем паддинг батча Sample Factory (где env < 0 или step < 0)
        valid_mask = (
            (env_ids >= 0)
            & (agent_ids >= 0)
            & (steps >= 0)
            & (agent_ids < num_agents)
        )

        if metadata.shape[1] > 3:
            # Проверяем флаг активности конкретно этого агента
            agent_active = torch.gather(
                metadata[:, 3 : 3 + num_agents] > 0,
                dim=1,
                index=torch.clamp(agent_ids, 0, num_agents - 1).unsqueeze(1),
            ).squeeze(1)
            valid_mask = valid_mask & agent_active

        # Уникальный 64-битный хэш для пары (env_id, step)
        # Битовый сдвиг исключает коллизии между разными окружениями и шагами
        pair_keys = (env_ids.to(torch.int64) << 32) | (
            steps.to(torch.int64) & 0xFFFFFFFF
        )
        # Для невалидных строк ставим заведомо отдельный ключ
        pair_keys = torch.where(
            valid_mask, pair_keys, torch.tensor(-1, dtype=torch.int64, device=device)
        )

        # Находим уникальные временные точки всех команд за O(B)
        unique_keys, inverse_indices = torch.unique(pair_keys, return_inverse=True)
        num_groups = unique_keys.size(0)

        # Таблица соответствия: (Группа, Слот_Агента) -> Индекс в батче B
        group_table = torch.full(
            (num_groups, num_agents),
            fill_value=pad_idx,
            dtype=torch.long,
            device=device,
        )

        # Заполняем таблицу только валидными агентами
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_indices.numel() > 0:
            valid_groups = inverse_indices[valid_indices]
            valid_agents = agent_ids[valid_indices]
            group_table[valid_groups, valid_agents] = valid_indices

        # Каждому сэмплу достаем индексы всех членов его команды в этот момент
        global_state_indices = group_table[inverse_indices]

        # Для паддинг-строк батча принудительно зануляем все слоты
        global_state_indices = torch.where(
            valid_mask.unsqueeze(1),
            global_state_indices,
            torch.tensor(pad_idx, dtype=torch.long, device=device),
        )

        # Извлекаем финальный батч (B, num_agents, layer_size)
        global_memory_batch = state_padded[global_state_indices]
        return global_memory_batch, global_state_indices

    def forward(
        self,
        head_output,
        rnn_states=None,
        agent_memory=None,
        global_memory=None,
        history_seq=None,
        reward_seq=None,
        action_seq=None,
        env_agent_buffer_rollout_info=None,
        values_only=False,
        global_state_indices=None,
        custom_num_agents=None,
    ):
        num_agents = (
            custom_num_agents if custom_num_agents is not None else self.num_agents
        )
        batch_size = head_output.size(0)
        device = head_output.device

        # 1. Приводим выход энкодера (например, 128) к скрытому размеру трансформера (512)
        feat_end = head_output.size(-1)
        if self.sub_env_id_dim > 0:
            agent_sub_env = head_output[:, feat_end - self.sub_env_id_dim : feat_end]
            feat_end -= self.sub_env_id_dim
        else:
            agent_sub_env = None
        if self.radio_xy_dim > 0:
            agent_pos = head_output[:, feat_end - self.radio_xy_dim : feat_end]
            feat_end -= self.radio_xy_dim
        else:
            agent_pos = None
        obs_feat = head_output[:, :feat_end]

        inp = self.in_proj(obs_feat)

        # 2. Инициализация и построчный сброс памяти (БЕЗ синхронизации с CPU)
        is_zero_row = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)
        if self.use_memory:
            if agent_memory is None:
                state = self.initial_agent_memory.unsqueeze(0).expand(batch_size, -1)
                is_zero_row.fill_(True)
            elif self.mem_recurrence:
                is_zero_row = agent_memory.abs().sum(dim=-1, keepdim=True) < 1e-6
                init_state = self.initial_agent_memory.unsqueeze(0).expand(
                    batch_size, -1
                )
                state = torch.where(is_zero_row, init_state, agent_memory)
            else:
                state = agent_memory
        else:
            state = None

        # 3. Сборка последовательности токенов: [Память] + [История] + [Текущий шаг]
        tokens = []
        if self.use_memory:
            tokens.append(state.unsqueeze(1) + self.mem_token_embed)

        seq_len_history = 0
        history_seq_full = None
        if history_seq is not None and history_seq.size(1) > 0:
            history_seq_full = history_seq.unflatten(dim=1, sizes=(-1, self.layer_size))
            buf_len = history_seq_full.size(1)
            use_len = (
                buf_len
                if self.history_len is None or self.history_len < 0
                else min(self.history_len, buf_len)
            )
            if use_len > 0:
                hist_window = history_seq_full[:, -use_len:, :]
                seq_len_history = use_len
                hist_pos = torch.arange(
                    0, seq_len_history, dtype=torch.long, device=device
                ).unsqueeze(0)
                tokens.append(hist_window + self.wpe(hist_pos))

        cur_pos = torch.tensor(
            [seq_len_history], dtype=torch.long, device=device
        ).unsqueeze(0)
        tokens.append(inp.unsqueeze(1) + self.wpe(cur_pos))
        seq = torch.cat(tokens, dim=1)

        metadata = env_agent_buffer_rollout_info
        if metadata is not None and metadata.numel() == 0:
            metadata = None

        # Фаза 1 (при sync_comm=True): формируем намерение/сообщение на текущем такте t
        intent = None
        if self.sync_comm:
            phase1_out = self.phase1_block(seq)
            seq = phase1_out[0] if isinstance(phase1_out, tuple) else phase1_out
            if self.use_memory:
                intent_in = torch.cat([seq[:, 0, :], seq[:, -1, :]], dim=-1)
            else:
                intent_in = torch.cat([seq[:, -1, :], seq[:, -1, :]], dim=-1)
            intent = self.intent_proj(self.intent_ln(intent_in))

        global_memory_batch = None
        raw_sync_global = None
        cross_mask = None

        if self.use_global_memory:
            if self.sync_comm:
                if metadata is not None:
                    global_memory_batch, global_state_indices = (
                        self._gather_global_memory(
                            intent, metadata, num_agents=num_agents
                        )
                    )
                elif global_memory is not None:
                    global_memory_batch = global_memory.unflatten(
                        1, (num_agents, self.layer_size)
                    )
                else:
                    global_memory_batch = inp.new_zeros(
                        batch_size, num_agents, self.layer_size
                    )
                raw_sync_global = global_memory_batch
            else:
                # Прежняя логика без sync_comm
                if global_memory is None:
                    if not values_only and state is not None:
                        global_memory_batch, global_state_indices = (
                            self._gather_global_memory(
                                state, metadata, num_agents=num_agents
                            )
                        )
                    else:
                        global_memory_batch = inp.new_zeros(
                            batch_size, num_agents, self.layer_size
                        )
                else:
                    global_memory_batch = global_memory.unflatten(
                        1, (num_agents, self.layer_size)
                    )
                    if not values_only and state is not None and is_zero_row.any():
                        fresh_global, global_state_indices = self._gather_global_memory(
                            state, metadata, num_agents=num_agents
                        )
                        global_memory_batch = torch.where(
                            is_zero_row.unsqueeze(-1), fresh_global, global_memory_batch
                        )

            present = (
                global_state_indices < batch_size
                if global_state_indices is not None
                else None
            )

            slots = torch.arange(num_agents, device=device)
            if metadata is None:
                agent_ids = torch.arange(batch_size, device=device) % num_agents
            else:
                agent_ids = metadata[:, 1].long()

            # Роли: "Я" vs "Напарник"
            is_self = (slots == agent_ids[:, None])  # (B, N)

            raw_intents = global_memory_batch
            diff = None
            chebyshev = None

            if self.use_sector_comm:
                if agent_pos is not None and global_state_indices is not None:
                    pos_padded = torch.cat(
                        [agent_pos, agent_pos.new_zeros(1, 2)], dim=0
                    )
                    safe_idx = torch.clamp(global_state_indices, 0, batch_size)
                    team_pos = pos_padded[safe_idx]  # (B, N, 2)

                    diff = (team_pos - agent_pos.unsqueeze(1)).round()
                    sx = torch.sign(diff[..., 0]).long()  # -1:N, 0, +1:S
                    sy = torch.sign(diff[..., 1]).long()  # -1:W, 0, +1:E
                    sector_id = (sx + 1) * 3 + (sy + 1)   # 0..8

                    chebyshev = torch.maximum(diff[..., 0].abs(), diff[..., 1].abs())
                    if self.sector_rings == 2:
                        ring2_id = 10 + sector_id - (sector_id > 4).long()
                        sector_id = torch.where(
                            (chebyshev >= 2) & (chebyshev <= self.near_radius),
                            ring2_id,
                            sector_id,
                        )
                    sector_id = torch.where(
                        (chebyshev > self.near_radius) | ~present,
                        torch.full_like(sector_id, 9),
                        sector_id,
                    )
                    sector_id = torch.where(
                        is_self,
                        torch.full_like(sector_id, 4),
                        sector_id,
                    )
                else:
                    sector_id = torch.where(
                        is_self,
                        torch.full((batch_size, num_agents), 4, dtype=torch.long, device=device),
                        torch.full((batch_size, num_agents), 9, dtype=torch.long, device=device),
                    )
                roles = self.sector_embed(sector_id)
            else:
                roles = torch.where(
                    is_self.unsqueeze(-1), self.self_embed, self.other_embed
                )

            if metadata is not None and metadata.shape[1] >= 3 + num_agents:
                active = metadata[:, 3 : 3 + num_agents] > 0
            else:
                active = torch.ones(
                    (batch_size, num_agents), dtype=torch.bool, device=device
                )

            if present is not None:
                active = active & present

            if agent_sub_env is not None and global_state_indices is not None:
                sub_padded = torch.cat(
                    [agent_sub_env, agent_sub_env.new_full((1, self.sub_env_id_dim), -1.0)],
                    dim=0,
                )
                safe_idx = torch.clamp(global_state_indices, 0, batch_size)
                team_sub_env = sub_padded[safe_idx].squeeze(-1)  # (B, N)
                same_sub_env = (
                    team_sub_env.round().long()
                    == agent_sub_env.squeeze(-1).round().long().unsqueeze(1)
                )
                active = active & same_sub_env

            if self.far_sector_pool:
                if diff is not None and chebyshev is not None:
                    is_far_peer = active & (~is_self) & (chebyshev > self.near_radius)
                    angle = torch.atan2(diff[..., 1], diff[..., 0])
                    far_bin = torch.remainder(
                        torch.round(angle / (math.pi / 4.0)).long(), 8
                    )
                else:
                    is_far_peer = torch.zeros_like(active)
                    far_bin = torch.zeros(
                        (batch_size, num_agents), dtype=torch.long, device=device
                    )

                bins_arange = torch.arange(8, device=device)
                # (B, 8, N): агент j активен, d > near_radius и попадает в 45°-сектор k
                far_dir_mask = is_far_peer.unsqueeze(1) & (
                    far_bin.unsqueeze(1) == bins_arange.view(1, 8, 1)
                )
                far_counts = far_dir_mask.sum(dim=-1, keepdim=True)  # (B, 8, 1)
                far_allowed = far_counts.squeeze(-1) > 0  # (B, 8)
                far_weights = far_dir_mask.to(raw_intents.dtype) / far_counts.clamp(
                    min=1
                ).to(raw_intents.dtype)
                far_intents = torch.bmm(far_weights, raw_intents)  # (B, 8, D)
                far_roles = self.far_sector_embed(bins_arange).unsqueeze(0)  # (1, 8, D)
                far_density = self.far_count_proj(
                    torch.log1p(far_counts.to(raw_intents.dtype))
                )
                far_memory = self.mem_ln(far_intents + far_roles + far_density)
                far_memory = far_memory.masked_fill(~far_allowed.unsqueeze(-1), 0.0)

                near_allowed = active & (~is_far_peer)
                any_allowed = near_allowed.any(dim=1, keepdim=True) | far_allowed.any(
                    dim=1, keepdim=True
                )
                near_allowed = near_allowed | (~any_allowed & (slots == 0))
                near_memory = self.mem_ln(raw_intents + roles).masked_fill(
                    ~near_allowed.unsqueeze(-1), 0.0
                )

                global_memory_batch = torch.cat([near_memory, far_memory], dim=1)
                allowed = torch.cat([near_allowed, far_allowed], dim=1)
            else:
                global_memory_batch = self.mem_ln(raw_intents + roles)
                allowed = active | (~active.any(dim=1, keepdim=True) & (slots == 0))
                global_memory_batch = global_memory_batch.masked_fill(
                    ~allowed.unsqueeze(-1), 0.0
                )

            mask_val = torch.tensor(-1e4, dtype=seq.dtype, device=device)
            cross_mask = torch.where(
                allowed, torch.tensor(0.0, dtype=seq.dtype, device=device), mask_val
            )[:, None, None, :]

        # Фаза 2: cross-attention на свежий global_memory_batch + финальное решение
        for block in self.core_transformer:
            outputs = block(
                seq,
                encoder_hidden_states=global_memory_batch,
                encoder_attention_mask=cross_mask,
            )
            seq = outputs[0] if isinstance(outputs, tuple) else outputs

        attn_output = self.ln_f(seq)

        attended_inp = attn_output[:, -1, :]
        out = self.out_proj(attended_inp)

        if self.use_memory:
            attended_state = attn_output[:, 0, :]
            new_state = self.state_proj(attended_state)
        else:
            new_state = inp

        new_history_seq = None
        if history_seq_full is not None:
            new_history_seq = torch.cat(
                [history_seq_full[:, 1:], inp.unsqueeze(1)], dim=1
            )
            new_history_seq = new_history_seq.flatten(start_dim=1)

        if self.use_global_memory:
            if values_only:
                new_global_memory = global_memory
            elif self.sync_comm:
                # Буферу Sample Factory отдаём сырые векторы без лишнего gather и без висячего графа
                new_global_memory = raw_sync_global.detach().flatten(start_dim=1)
            else:
                new_global_memory, global_state_indices = self._gather_global_memory(
                    new_state, metadata, num_agents=num_agents
                )
                new_global_memory = new_global_memory.flatten(start_dim=1)
        else:
            new_global_memory = global_memory

        return (
            out,
            rnn_states,
            {
                "agent_new_memory": new_state,
                "new_history_seq": new_history_seq,
                "new_global_memory": new_global_memory,
                "global_state_indices": global_state_indices,
            },
        )
