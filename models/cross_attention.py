

import torch
from torch import nn



class FFN(nn.Module):
    def __init__(self, dim: int, n_hidden: int):
        # dim       the dimension of the input
        # n_hidden  the width of the linear layer

        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x         the input. shape: (B x T x dim)

        # Outputs:
        # out       the output of the feed-forward network: (B x T x dim)
        return self.net(x)


class MultiHeadedCrossAttention(nn.Module):
    def __init__(self, q_dim: int, dim: int, n_hidden: int, num_heads: int):
        # dim: the dimension of the input
        # n_hidden: the hidden dimenstion for the attention layer
        # num_heads: the number of attention heads

        super().__init__()

        # self.heads = nn.ModuleList([CrossAttentionHead(q_dim, dim, n_hidden) for _ in range(num_heads)])
        # self.W_KV = nn.Linear(dim, n_hidden * num_heads)
        # self.W_Q = nn.Linear(q_dim, n_hidden * num_heads)
        self.mha = nn.MultiheadAttention(embed_dim=n_hidden * num_heads, num_heads=num_heads, batch_first=True)
        # self.W_O = nn.Linear(n_hidden * num_heads, q_dim)

    # @jit.script_method
    def forward(self, x: torch.Tensor, context: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. If None, ignore. If not None, then mask[b, i, j]
        #                  contains 1 if (in batch b) token i should attend on token j and 0
        #                  otherwise. shape: (B x T x T)
        #
        # Outputs:
        # attn_output      the output of performing multi-headed self-attention on x.
        #                  shape: (B x T x dim)
        # attn_alphas      the attention weights of each of the attention heads.
        #                  shape: (B x Num_heads x T x T)

        # Attn_outputs = []
        #
        # for head in self.heads:
        #     attn_output = head(x, context)
        #     Attn_outputs.append(attn_output)
        #
        # attn_output = self.W_O(torch.cat(Attn_outputs, dim=-1))
        #
        # return attn_output
        # context = self.W_KV(context)
        # x = self.W_Q(x)
        output, _ = self.mha(
            query=x,
            key=context,
            value=context,
            need_weights=False,
            attn_mask=attn_mask
        )
        # output = self.W_O(output)
        return output


class CrossAttentionResidual(nn.Module):
    def __init__(self, q_dim: int, dim: int, attn_dim: int, mlp_dim: int, num_heads: int):
        # dim       the dimension of the input
        # attn_dim  the hidden dimension of the attention layer
        # mlp_dim   the hidden layer of the FFN
        # num_heads the number of heads in the attention layer

        super().__init__()

        self.attn = MultiHeadedCrossAttention(q_dim, dim, attn_dim, num_heads)
        self.ffn = FFN(q_dim, mlp_dim)
        self.layer_norm = nn.Sequential(nn.LayerNorm(q_dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. If None, ignore. If not None, then mask[b, i, j]
        #                  contains 1 if (in batch b) token i should attend on token j and 0
        #                  otherwise. shape: (B x T x T)
        #
        # Outputs:
        # attn_output      shape: (B x T x dim)
        # attn_alphas      the attention weights of each of the attention heads.
        #                  shape: (B x Num_heads x T x T)

        attn_out = self.attn(x=x, context=context, attn_mask=attn_mask)
        x = attn_out + x
        x = self.ffn(x) + x
        x = self.layer_norm(x)

        return x

class MulitLayerCrossAttentionResidual(nn.Module):
    def __init__(self, q_dim: int, dim: int, attn_dim: int, mlp_dim: int, num_heads: int, num_layers: int):
        # dim       the dimension of the input
        # attn_dim  the hidden dimension of the attention layer
        # mlp_dim   the hidden layer of the FFN
        # num_heads the number of heads in the attention layer
        # num_layers the number of attention layers.

        super().__init__()

        self.redim_context = nn.Linear(dim, attn_dim * num_heads)
        self.redim_x = nn.Linear(q_dim, attn_dim * num_heads)

        self.layers = nn.ModuleList([CrossAttentionResidual(attn_dim * num_heads, attn_dim * num_heads, attn_dim, mlp_dim, num_heads) for _ in range(num_layers)])

        self.redim_out = nn.Linear(attn_dim * num_heads, q_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. Pass this to each of the AttentionResidual layers!
        #                  shape: (B x T x T)
        #
        # Outputs:
        # attn_output      shape: (B x T x dim)
        # attn_alphas      If return_attn is False, return None. Otherwise return the attention weights
        #                  of each of each of the attention heads for each of the layers.
        #                  shape: (B x Num_layers x Num_heads x T x T)

        x = self.redim_x(x)
        context = self.redim_context(context)

        for layer in self.layers:
            x = layer(x, context, attn_mask)

        output = self.redim_out(x)

        return output