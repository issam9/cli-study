from collections import defaultdict

import numpy as np
import torch

COMPONENTS = ("mlp", "q_proj", "v_proj", "o_proj")
ATTN_COMPONENTS = ("q_proj", "v_proj", "o_proj")


def register_plnd_hooks(model: torch.nn.Module):
    hooks = []
    layer_reps = defaultdict(dict)

    for layer_idx, block in enumerate(model.transformer.h):
        w_down_norms = torch.norm(block.mlp.c_proj.weight.detach(), p=2, dim=1)
        num_heads = block.attn.num_heads
        hidden_size = block.attn.embed_dim
        head_dim = hidden_size // num_heads
        scale = 1.0 / (head_dim ** 0.5)

        def mlp_hook(module, inp, output, l_idx=layer_idx, norms=w_down_norms):
            layer_reps["mlp"][l_idx] = output.detach() * norms

        hooks.append(block.mlp.act.register_forward_hook(mlp_hook))

        def attn_hook(
            module,
            inp,
            output,
            l_idx=layer_idx,
            n_h=num_heads,
            h_d=head_dim,
            h_s=hidden_size,
            sc=scale,
            attn_mod=block.attn,
        ):
            qkv = output.detach()
            batch_size, seq_len, _ = qkv.shape
            query, key, value = qkv.split(h_s, dim=2)

            query = query.view(batch_size, seq_len, n_h, h_d).permute(0, 2, 1, 3)
            key = key.view(batch_size, seq_len, n_h, h_d).permute(0, 2, 1, 3)
            value = value.view(batch_size, seq_len, n_h, h_d).permute(0, 2, 1, 3)

            layer_reps["v_proj"][l_idx] = value.permute(0, 2, 1, 3).reshape(batch_size, seq_len, h_s)

            key_t = key.transpose(-1, -2)
            attn_weights = torch.matmul(query, key_t) * sc
            causal_mask = attn_mod.bias[:, :, :seq_len, :seq_len].bool()
            attn_weights = torch.where(causal_mask, attn_weights, -1e4)
            attn_weights_soft = torch.softmax(attn_weights, dim=-1)

            attn_output = torch.matmul(attn_weights_soft, value)
            layer_reps["o_proj"][l_idx] = attn_output.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, h_s)

            last_idx = layer_reps.get("_last_idx")
            if last_idx is not None:
                b_idx = torch.arange(batch_size, device=qkv.device)
                q_sel = query[b_idx, :, last_idx, :].unsqueeze(2)
                aw_sel = attn_weights[b_idx, :, last_idx, :].unsqueeze(2)
                aws_sel = attn_weights_soft[b_idx, :, last_idx, :].unsqueeze(2)
                cm_sel = causal_mask[:, :, last_idx, :].permute(2, 0, 1, 3).unsqueeze(3)

                delta = (q_sel.unsqueeze(-1) * key_t.unsqueeze(2)) * sc
                attn_without_d = torch.where(cm_sel, aw_sel.unsqueeze(3) - delta, -1e4)
                attn_without_d = torch.softmax(attn_without_d, dim=-1)
                diff = attn_without_d - aws_sel.unsqueeze(3)
                layer_reps["q_proj_last"][l_idx] = torch.sum(diff * diff, dim=-1).squeeze(2).reshape(batch_size, h_s)
            else:
                delta = (query.unsqueeze(-1) * key_t.unsqueeze(2)) * sc
                attn_without_d = torch.where(causal_mask.unsqueeze(3), attn_weights.unsqueeze(3) - delta, -1e4)
                attn_without_d = torch.softmax(attn_without_d, dim=-1)
                diff = attn_without_d - attn_weights_soft.unsqueeze(3)
                layer_reps["q_proj"][l_idx] = (
                    torch.sum(diff * diff, dim=-1).permute(0, 2, 1, 3).reshape(batch_size, seq_len, h_s)
                )

        hooks.append(block.attn.c_attn.register_forward_hook(attn_hook))

    return hooks, layer_reps


def apply_component_ablation_hooks(model: torch.nn.Module, mask_dict: dict):
    handles = []
    device = model.device

    for layer_idx in range(model.config.n_layer):
        block = model.transformer.h[layer_idx]

        mlp_mask = mask_dict.get("mlp", [])
        if len(mlp_mask) > 0:
            mlp_idx = np.where(mlp_mask[layer_idx] == 1)[0]
            if len(mlp_idx) > 0:
                intermediate_size = block.mlp.c_fc.weight.shape[1]
                m_tensor = torch.ones(intermediate_size, device=device, dtype=torch.float32)
                m_tensor[mlp_idx] = 0.0

                def mlp_hook(module, inp, output, m=m_tensor):
                    return output * m

                handles.append(block.mlp.act.register_forward_hook(mlp_hook))

        q_mask = mask_dict.get("q_proj", [])
        v_mask = mask_dict.get("v_proj", [])
        q_idx = np.where(q_mask[layer_idx] == 1)[0] if len(q_mask) > 0 else []
        v_idx = np.where(v_mask[layer_idx] == 1)[0] if len(v_mask) > 0 else []

        if len(q_idx) > 0 or len(v_idx) > 0:
            hidden_size = block.attn.embed_dim
            qt_tensor = torch.ones(hidden_size, device=device, dtype=torch.float32)
            vt_tensor = torch.ones(hidden_size, device=device, dtype=torch.float32)
            if len(q_idx) > 0:
                qt_tensor[q_idx] = 0.0
            if len(v_idx) > 0:
                vt_tensor[v_idx] = 0.0
            qkv_mask = torch.cat([qt_tensor, qt_tensor, vt_tensor], dim=-1)

            def qv_hook(module, inp, output, mask=qkv_mask):
                return output * mask

            handles.append(block.attn.c_attn.register_forward_hook(qv_hook))

        o_mask = mask_dict.get("o_proj", [])
        if len(o_mask) > 0:
            o_idx = np.where(o_mask[layer_idx] == 1)[0]
            if len(o_idx) > 0:
                hidden_size = block.attn.embed_dim
                om_tensor = torch.ones(hidden_size, device=device, dtype=torch.float32)
                om_tensor[o_idx] = 0.0

                def o_hook(module, inp, om=om_tensor):
                    return (inp[0] * om,)

                handles.append(block.attn.c_proj.register_forward_pre_hook(o_hook))

    return handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()
