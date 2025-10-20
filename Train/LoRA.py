import copy
from typing import Optional, Tuple, Union

import torch
from torch import nn
from transformers.activations import QuickGELUActivation
from transformers.modeling_attn_mask_utils import AttentionMaskConverter, _prepare_4d_attention_mask, \
    _create_4d_causal_attention_mask
from transformers.modeling_outputs import BaseModelOutputWithPooling
import random
# from misc.misc import freeze_no_lora_layers



class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha_init):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha_init  #nn.Parameter(torch.tensor([alpha_init]))
        # self.alphaLinear = nn.Linear(in_dim, 1)

    def forward(self, x):
        alpha = self.alpha#self.alphaLinear(x).sigmoid()
        x = alpha * (x @ self.A @ self.B)
        return x


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)


class Adapter(nn.Module):
    def __init__(self, dim, adapter_size=None):
        super().__init__()
        self.dim = dim
        if adapter_size is None:
            adapter_size = dim // 2
        self.adapter = nn.Sequential(
            nn.Linear(dim, adapter_size),
            nn.ReLU(),
            nn.Linear(adapter_size, dim)
        )
        # 第一层初始化为全0
        nn.init.zeros_(self.adapter[0].weight)
        nn.init.zeros_(self.adapter[0].bias)
        # 第二层初始化为全0
        nn.init.zeros_(self.adapter[2].weight)
        nn.init.zeros_(self.adapter[2].bias)

    def forward(self, x):
        return self.adapter(x) + x


class AdapterWrapper(nn.Module):
    def __init__(self, model, dim, adapter_size=None, alpha_init=1.0):
        super().__init__()
        self.model = model
        self.dim = dim
        if adapter_size is None:
            adapter_size = dim // 2
        self.adapter = Adapter(dim, adapter_size)
        self.alpha = alpha_init#nn.Parameter(torch.tensor([alpha_init]))

    def forward(self, x):
        original = self.model(x)
        # adapter_out = self.adapter(x)
        return self.adapter(original) * self.alpha + original  # 串行+残差连接

def freeze_no_lora_layers(model):
     for name, param in model.named_parameters():
        # print(name)
        # if "prompt" not in name and "visual.transformer" not in name: #
        if "lora" not in name: #
            param.requires_grad = False
        else:
            print(name)

class CLIPAttentionWrapper(nn.Module):
    def __init__(self, attention, rank=4, alpha=1.0):
        super().__init__()
        self.attention = attention
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"]:  # ["q_proj", "k_proj", "v_proj", "out_proj"] ["q_proj", "v_proj", ]
            linear = getattr(attention, name)
            new_linear = LinearWithLoRA(linear, rank, alpha)
            setattr(attention, name, new_linear)
        freeze_no_lora_layers(attention)

    def forward(self, hidden_states, attention_mask, causal_attention_mask, output_attentions):
        return self.attention(hidden_states, attention_mask, causal_attention_mask, output_attentions)


class CLIPEncoderLayerWrapper(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

        # 为MLP层添加adapter
        # mlp = layer.mlp
        # new_mlp = AdapterWrapper(mlp, 768, 384)
        # setattr(layer, 'mlp', new_mlp)
        # freeze_no_lora_layers(self.layer)
        self.layer.self_attn = CLIPAttentionWrapper(layer.self_attn, rank=16, alpha=0.5)


    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor,
            causal_attention_mask: torch.Tensor,
            output_attentions: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
                `(config.encoder_attention_heads,)`.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
        """

        batch, patch_len, dim = hidden_states.size()
        # 从这往上 新加的
        residual = hidden_states

        hidden_states = self.layer.layer_norm1(hidden_states)
        hidden_states, attn_weights = self.layer.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
        )
        # hidden_states = self.space_adapter(hidden_states)
        hidden_states = residual + hidden_states


        residual = hidden_states
        hidden_states = self.layer.layer_norm2(hidden_states)
        hidden_states = self.layer.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs



class CLIPVisionEmbeddingsWrapper(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))

        self.patch_embedding = nn.Conv2d(
            in_channels=3, out_channels=self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size, bias=False
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)))

    def forward(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
        batch_size = pixel_values.shape[0]
        patch_embeds = self.patch_embedding(pixel_values)  # shape = [*, width, grid, grid]
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        embeddings = embeddings + self.position_embedding(self.position_ids)
        return embeddings

class CLIPVisionTransformerWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config

        for i, layer in enumerate(model.encoder.layers):
            if i < len(model.encoder.layers) - 4:
                continue
            layer_wrapper = CLIPEncoderLayerWrapper(layer)
            setattr(model.encoder.layers, f'{i}', layer_wrapper)
        self.mask_token = nn.Parameter(torch.zeros(768))
        self.mask_rate = 0.5

    def forward(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            interpolate_pos_encoding: bool = False,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        r"""
        Returns:

        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        hidden_states = self.model.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        hidden_states = self.model.pre_layrnorm(hidden_states)

        encoder_outputs = self.model.encoder(
            inputs_embeds=hidden_states,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        last_hidden_state = encoder_outputs[0]
        pooled_output = last_hidden_state[:, 0, :]
        pooled_output = self.model.post_layernorm(pooled_output)

        if not return_dict:
            return (last_hidden_state, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

class CLIPTextTransformerWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config

        # 替换每一层的 self_attn 为 LoRA 版本
        for i, layer in enumerate(model.encoder.layers):
            if i < len(model.encoder.layers) - 4:
                continue
            layer_wrapper = CLIPEncoderLayerWrapper(layer)
            setattr(model.encoder.layers, f'{i}', layer_wrapper)

    def forward(
            self,
            input_ids: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        r"""
        Returns:

        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is None:
            raise ValueError("You have to specify input_ids")

        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_shape[-1])

        hidden_states = self.model.embeddings(input_ids=input_ids, position_ids=position_ids)

        # CLIP's text model uses causal mask, prepare it here.
        # https://github.com/openai/CLIP/blob/cfcffb90e69f37bf2ff1e988237a0fbe41f33c04/clip/model.py#L324
        causal_attention_mask = _create_4d_causal_attention_mask(
            input_shape, hidden_states.dtype, device=hidden_states.device
        )

        # expand attention_mask
        if attention_mask is not None and not self.model._use_flash_attention_2:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_states.dtype)

        encoder_outputs = self.model.encoder(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        last_hidden_state = encoder_outputs[0]
        last_hidden_state = self.model.final_layer_norm(last_hidden_state)

        if self.model.eos_token_id == 2:
            # The `eos_token_id` was incorrect before PR #24773: Let's keep what have been done here.
            # A CLIP model with such `eos_token_id` in the config can't work correctly with extra new tokens added
            # ------------------------------------------------------------
            # text_embeds.shape = [batch_size, sequence_length, transformer.width]
            # take features from the eot embedding (eot_token is the highest number in each sequence)
            # casting to torch.int for onnx compatibility: argmax doesn't support int64 inputs with opset 14
            pooled_output = last_hidden_state[
                torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
                input_ids.to(dtype=torch.int, device=last_hidden_state.device).argmax(dim=-1),
            ]
        else:
            # The config gets updated `eos_token_id` from PR #24773 (so the use of exta new tokens is possible)
            pooled_output = last_hidden_state[
                torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
                    # We need to get the first position of `eos_token_id` value (`pad_token_ids` might equal to `eos_token_id`)
                    # Note: we assume each sequence (along batch dim.) contains an  `eos_token_id` (e.g. prepared by the tokenizer)
                (input_ids.to(dtype=torch.int, device=last_hidden_state.device) == self.model.eos_token_id)
                .int()
                .argmax(dim=-1),
            ]

        if not return_dict:
            return (last_hidden_state, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )