import torch.nn as nn
import torch
import numpy as np

from models.activations import Tanh
from typing import Tuple, Optional
import time
from models.locationencoder.locationencoder import LocationEncoder
from models.cross_attention import MulitLayerCrossAttentionResidual


class AttentionHead(nn.Module):
    def __init__(self, dim: int, n_hidden: int):
        # dim: the dimension of the input
        # n_hidden: the dimension of the keys, queries, and values

        super().__init__()

        self.W_K = nn.Linear(dim, n_hidden)  # W_K weight matrix
        self.W_Q = nn.Linear(dim, n_hidden)  # W_Q weight matrix
        self.W_V = nn.Linear(dim, n_hidden)  # W_V weight matrix
        self.n_hidden = n_hidden

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. If None, ignore. If not
        # None, then mask[b, i, j]
        #                  contains 1 if (in batch b) token i should attend
        # on token j and 0
        #                  otherwise. shape: (B x T x T)
        #
        # Outputs:
        # attn_output      the output of performing self-attention on x.
        # shape: (B x T x n_hidden)
        # alpha            the attention weights (after softmax). shape: (B x T x T)

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)
        # (B x T x n_hidden)
        # print('x', x.shape)
        # print('attn_mask', attn_mask.shape)

        # # check nan values
        # print('Q', torch.isnan(Q).sum())
        # print('K', torch.isnan(K).sum())
        # print('V', torch.isnan(V).sum())

        pre_alpha = torch.bmm(Q, K.transpose(1, 2)) / np.sqrt(self.n_hidden)

        # print('pre_alpha', pre_alpha.shape)
        # (B x T x T)

        if attn_mask is not None:
            # print('pre_alpha', pre_alpha)
            pre_alpha.masked_fill_(attn_mask == 1, -1e9)
            # print('pre_alpha', pre_alpha)

        # print('pre_alpha', torch.isnan(pre_alpha).sum())

        alpha = torch.softmax(pre_alpha, dim=-1)
        # (B x T x T)

        attn_output = torch.bmm(alpha, V)
        # (B x T x n_hidden)

        return attn_output, alpha


class MultiHeadedAttention(nn.Module):
    def __init__(self, dim: int, n_hidden: int, num_heads: int):
        # dim: the dimension of the input
        # n_hidden: the hidden dimenstion for the attention layer
        # num_heads: the number of attention heads

        super().__init__()

        self.heads = nn.ModuleList(
            [AttentionHead(dim, n_hidden) for _ in range(num_heads)]
        )

        self.W_O = nn.Linear(n_hidden * num_heads, dim)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor], return_att: Optional[bool] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. If None, ignore. If not None,
        # then mask[b, i, j]
        #                  contains 1 if (in batch b) token i should
        # attend on token j and 0
        #                  otherwise. shape: (B x T x T)
        #
        # Outputs:
        # attn_output      the output of performing multi-headed self-attention on x.
        #                  shape: (B x T x dim)
        # attn_alphas      the attention weights of each of the attention heads.
        #                  shape: (B x Num_heads x T x T)

        Attn_outputs = []
        Attn_alphas = []

        for head in self.heads:
            attn_output, attn_alpha = head(x, attn_mask)
            Attn_outputs.append(attn_output)
            Attn_alphas.append(attn_alpha)

        attn_output = self.W_O(torch.cat(Attn_outputs, dim=-1))
        attn_alphas = torch.stack(Attn_alphas, dim=1)



        return attn_output, attn_alphas

class MultiHeadedAttentionPytorch(nn.Module):
    def __init__(self, dim: int, n_hidden: int, num_heads: int):
        # dim: the dimension of the input
        # n_hidden: the hidden dimenstion for the attention layer
        # num_heads: the number of attention heads

        super().__init__()

        self.mha = nn.MultiheadAttention(embed_dim=num_heads*n_hidden, num_heads=num_heads, batch_first=True, dropout=0.0)


    def forward(
    self, x: torch.Tensor, attn_mask: Optional[torch.Tensor], return_att: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    # ...
        output, attn_weights = self.mha(
            query=x,
            key=x,
            value=x,
            attn_mask=attn_mask,
            need_weights=return_att   # <- always bool
        )
        return output, attn_weights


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


class AttentionResidual(nn.Module):
    def __init__(self, dim: int, attn_dim: int, mlp_dim: int, num_heads: int, pytorch: bool = False):

        super().__init__()

        if pytorch:
            self.attn = MultiHeadedAttentionPytorch(dim, attn_dim, num_heads)
        else:
            self.attn = MultiHeadedAttention(dim, attn_dim, num_heads)

        self.ffn = FFN(dim, mlp_dim)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. If None, ignore.
        # If not None, then mask[b, i, j]
        #                  contains 1 if (in batch b) token
        # i should attend on token j and 0
        #                  otherwise. shape: (B x T x T)
        #
        # Outputs:
        # attn_output      shape: (B x T x dim)
        # attn_alphas      the attention weights of each of the attention heads.
        #                  shape: (B x Num_heads x T x T)

        attn_out, alphas = self.attn(x=x, attn_mask=attn_mask)
        # print('num nans in attn_out', torch.isnan(attn_out).sum())
        x = attn_out + x
        x = self.ffn(x) + x

        # print('num nans in x after ffn', torch.isnan(x).sum())

        return x, alphas


class Transformer(nn.Module):
    def __init__(
        self, dim: int, attn_dim: int, mlp_dim: int, num_heads: int, num_layers: int, pytorch: bool = False
    ):

        super().__init__()

        self.layers = nn.ModuleList(
            [
                AttentionResidual(dim, attn_dim, mlp_dim, num_heads, pytorch=pytorch)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor, return_attn=False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x                the inputs. shape: (B x T x dim)
        # attn_mask        an attention mask. Pass this to each of the
        # AttentionResidual layers!
        #                  shape: (B x T x T)
        #
        # Outputs:
        # attn_output      shape: (B x T x dim)
        # attn_alphas      If return_attn is False, return None. Otherwise return
        # the attention weights
        #                  of each of each of the attention heads for each
        # of the layers.
        #                  shape: (B x Num_layers x Num_heads x T x T)

        output, collected_attns = None, None

        Collected_attns = []

        for layer in self.layers:
            # print('num nans in x before layer', torch.isnan(x).sum())
            x, alpha = layer(x, attn_mask)
            # print('num nans in x after layer', torch.isnan(x).sum())
            Collected_attns.append(alpha)

        if return_attn:
            output = x
            collected_attns = torch.stack(Collected_attns, dim=1)
        else:
            output = x

        return output, collected_attns








class ViT_Global_Time_Step(nn.Module):
    def __init__(
        self,
        hidden_dim,
        output_dim,
        global_position_embedding,
        absolute_time_embedding,
        input_dim_era5,
        input_dim_gfs,
        input_dim_distance,
        input_dim_time,
        pytorch=False,
        nb_layers=8,
        nb_heads=8,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.use_gfs = True
        self.rel_distance = True
        self.time = True
        self.use_era5 = False
        self.use_trip_id = True
        self.use_pt_values = True

        self.global_position_embedding = global_position_embedding
        self.absolute_time_embedding = absolute_time_embedding
        self.use_close_unused = True
        self.embedding_mlp = nn.Sequential(
            nn.Linear(2, self.hidden_dim),
            Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            Tanh(),
        )
        self.pytorch = pytorch
        self.nb_layers = nb_layers
        self.nb_heads = nb_heads





        if self.use_gfs:
            self.embedding_mlp_gfs = nn.Sequential(
                nn.Linear(input_dim_gfs, self.hidden_dim),
                Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                Tanh(),
            )



            hidden_dim_temp = hidden_dim + hidden_dim

        else:
            hidden_dim_temp = hidden_dim

        if self.use_era5:
            self.embedding_mlp_era5 = nn.Sequential(
                nn.Linear(input_dim_era5, self.hidden_dim),
                Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                Tanh(),
            )

            hidden_dim_temp = hidden_dim_temp + hidden_dim


        if self.rel_distance:

            self.embedding_mlp_distance = nn.Sequential(
                nn.Linear(input_dim_distance, self.hidden_dim),
                Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                Tanh(),
            )

            self.pos_E = LocationEncoder("sphericalharmonics", "siren",
            dict(
                legendre_polys=10,
                dim_hidden=64,
                num_layers=2,
                num_classes=self.hidden_dim
            ))

            if self.global_position_embedding == 'both':
                hidden_dim_temp = hidden_dim_temp + self.hidden_dim

            hidden_dim_temp = hidden_dim_temp + hidden_dim

        if self.time:

            if self.absolute_time_embedding == 'absolute':
                self.embedding_mlp_time_absolute = nn.Sequential(
                    nn.Linear(4, self.hidden_dim),
                    Tanh(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    Tanh(),
                )

                # print('Using absolute time embedding')

            elif self.absolute_time_embedding == 'both':
                self.embedding_mlp_time_absolute = nn.Sequential(
                    nn.Linear(4, self.hidden_dim),
                    Tanh(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    Tanh(),
                )

                self.embedding_mlp_time_relative = nn.Sequential(
                    nn.Linear(input_dim_time, self.hidden_dim),
                    Tanh(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    Tanh(),
                )

                hidden_dim_temp = hidden_dim_temp + hidden_dim

                # print('Using both absolute and relative time embedding')

            else:

                self.embedding_mlp_time_relative = nn.Sequential(
                    nn.Linear(input_dim_time, self.hidden_dim),
                    Tanh(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    Tanh(),
                )

                # print('Using relative time embedding')

            hidden_dim_temp = hidden_dim_temp + hidden_dim


        if self.use_trip_id:
            self.embedding_mlp_trip_id = nn.Sequential(
                nn.Linear(1, self.hidden_dim),
                Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                Tanh(),
            )
            hidden_dim_temp = hidden_dim_temp + hidden_dim

        if self.use_pt_values:
            self.embedding_mlp_pt_values = nn.Sequential(
                nn.Linear(1, self.hidden_dim),
                Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                Tanh(),
            )
            hidden_dim_temp = hidden_dim_temp + hidden_dim



        self.reducing_history_mlp = nn.Sequential(
            nn.Linear(hidden_dim_temp, hidden_dim),
            Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            Tanh(),
        )



        self.transformer = Transformer(
            dim=self.hidden_dim,
            attn_dim=self.hidden_dim // self.nb_heads,
            mlp_dim=self.hidden_dim,
            num_heads=self.nb_heads,
            num_layers= self.nb_layers,
            pytorch=self.pytorch,
        )

        if self.use_era5:


            self.reducing_mlp = nn.Sequential(
                nn.Linear(hidden_dim_temp - 2*hidden_dim, hidden_dim),
                Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                Tanh(),
            )
        else:
            self.reducing_mlp = nn.Sequential(
                nn.Linear(hidden_dim_temp - hidden_dim, hidden_dim),
                Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                Tanh(),
            )

        if self.pytorch:
            self.cross_attention = MulitLayerCrossAttentionResidual(
            q_dim=self.hidden_dim,
            dim=self.hidden_dim,
            attn_dim=self.hidden_dim // self.nb_heads,
            mlp_dim=self.hidden_dim,
            num_heads=self.nb_heads,
            num_layers= self.nb_layers,
            )
        else:
            self.cross_attention = CrossAttention(self.hidden_dim)


        self.fnn_cross_attention = FFN(
            dim=self.hidden_dim,
            n_hidden=self.hidden_dim // 2,
        )

        self.layer_norm = nn.Sequential(nn.LayerNorm(self.hidden_dim))


        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )


    def forward(
        self,
        x_gfs=None,
        x_positions=None,
        x_time_absolute=None,
        x_data_era5_destination=None,
        x_trip_id=None,
        x_pt_values=None,
        x_close_unused=None,
        x_close_unused_gfs=None,
        x_close_unused_era5_data=None,
        x_close_unused_distance=None,
        x_close_unused_time_relative=None,
        x_close_unused_time_absolute=None,
        x_close_unused_trip_id=None,
        x_close_unused_pt_values=None,
        x_close_unused_mask=None,
        x_close_unused_positions=None,
        cross_attn_mask=None

    ):
        start_time = time.time()




        if self.use_gfs:

            n_obs_x_gfs, seq_len_x_gfs, n_vars_x_gfs = x_gfs.shape
            x_gfs = x_gfs.view(n_obs_x_gfs * seq_len_x_gfs, n_vars_x_gfs)

            x_destination = self.embedding_mlp_gfs(x_gfs)
            x_destination = x_destination.view(n_obs_x_gfs, seq_len_x_gfs, self.hidden_dim)



        # if self.use_era5:

        #     x_era5 = self.embedding_mlp_era5(x_data_era5_destination)

        #     if self.use_gfs:
        #         x_destination = torch.cat((x_destination, x_era5), dim=1)
        #     else:
        #         x_destination = x_era5



        if self.rel_distance:

            if self.global_position_embedding == 'global':
                # print('Using global position embedding')
                n_obs_x_positions, seq_len_x_positions, n_vars_x_positions = x_positions.shape
                x_positions = x_positions.view(n_obs_x_positions * seq_len_x_positions, n_vars_x_positions)
                x_positions = self.pos_E(x_positions)
                x_positions = x_positions.view(n_obs_x_positions, seq_len_x_positions, self.hidden_dim)
                pos_embedded = x_positions

            elif self.global_position_embedding == 'both':
                n_obs_x_positions, seq_len_x_positions, n_vars_x_positions = x_positions.shape
                x_positions = x_positions.view(n_obs_x_positions * seq_len_x_positions, n_vars_x_positions)
                x_positions_global = self.pos_E(x_positions)
                x_positions_global = x_positions_global.view(n_obs_x_positions, seq_len_x_positions, self.hidden_dim)
                # print('time after embedding global position', time.time() - start_time)
                n_obs_x_distance, seq_len_x_distance, n_vars_x_distance = x_distance.shape
                x_distance = x_distance.view(n_obs_x_distance * seq_len_x_distance, n_vars_x_distance)
                # print('time after reshaping distance', time.time() - start_time)
                x_distance = self.embedding_mlp_distance(x_distance)
                x_distance = x_distance.view(n_obs_x_distance, seq_len_x_distance, self.hidden_dim)
                # print('time after embedding distance', time.time() - start_time)
                pos_embedded = torch.cat((x_positions_global, x_distance), dim=2)
                # print('time after concatenating position and distance', time.time() - start_time)
                # print('Using both global position and distance embedding')

            else:
                n_obs_x_distance, seq_len_x_distance, n_vars_x_distance = x_distance.shape
                x_distance = x_distance.view(n_obs_x_distance * seq_len_x_distance, n_vars_x_distance)
                # print('time after reshaping distance', time.time() - start_time)
                x_distance = self.embedding_mlp_distance(x_distance)
                x_distance = x_distance.view(n_obs_x_distance, seq_len_x_distance, self.hidden_dim)



                pos_embedded = x_distance

            if self.use_gfs or self.use_era5:
                x_destination = torch.cat((x_destination, pos_embedded), dim=2)
            else:
                x_destination = pos_embedded

            # print('shape of x_destination after embedding distance', x_destination.shape)


            # print('num nans in x_destination 3', torch.isnan(x_destination).sum())


        if self.time:

            # print('x_time', x_time.shape)

            if self.absolute_time_embedding == 'both':
                n_obs_x_time_absolute, seq_len_x_time_absolute, n_vars_x_time_absolute = x_time_absolute.shape
                x_time_absolute = x_time_absolute.view(n_obs_x_time_absolute * seq_len_x_time_absolute, n_vars_x_time_absolute)
                # print('time after reshaping absolute time', time
                x_time_absolute = self.embedding_mlp_time_absolute(x_time_absolute)
                x_time_absolute = x_time_absolute.view(n_obs_x_time_absolute, seq_len_x_time_absolute, self.hidden_dim)
                # print('time after embedding absolute time', time.time() - start_time)
                n_obs_x_time_relative, seq_len_x_time_relative, n_vars_x_time_relative = x_time_relative.shape
                x_time_relative = x_time_relative.view(n_obs_x_time_relative * seq_len_x_time_relative, n_vars_x_time_relative)
                # print('time after reshaping relative time', time
                x_time_relative = self.embedding_mlp_time_relative(x_time_relative)
                x_time_relative = x_time_relative.view(n_obs_x_time_relative, seq_len_x_time_relative, self.hidden_dim)
                # print('time after embedding relative time', time.time() - start_time)

                x_time = torch.cat((x_time_absolute, x_time_relative), dim=2)
                # print('time after concatenating absolute and relative time', time.time() - start_time)
                # print('Using both absolute and relative time embedding')

            elif self.absolute_time_embedding == 'absolute':
                n_obs_x_time_absolute, seq_len_x_time_absolute, n_vars_x_time_absolute = x_time_absolute.shape
                x_time_absolute = x_time_absolute.view(n_obs_x_time_absolute * seq_len_x_time_absolute, n_vars_x_time_absolute)

                x_time = self.embedding_mlp_time_absolute(x_time_absolute)
                x_time = x_time.view(n_obs_x_time_absolute, seq_len_x_time_absolute, self.hidden_dim)
            else:
                n_obs_x_time_relative, seq_len_x_time_relative, n_vars_x_time_relative = x_time_relative.shape
                x_time_relative = x_time_relative.view(n_obs_x_time_relative * seq_len_x_time_relative, n_vars_x_time_relative)

                x_time = self.embedding_mlp_time_relative(x_time_relative)
                x_time = x_time.view(n_obs_x_time_relative, seq_len_x_time_relative, self.hidden_dim)

            if self.use_gfs or self.use_distance or self.use_era5:
                x_destination = torch.cat((x_destination, x_time), dim=2)
            else:
                x_destination = x_time

            # print('shape of x_destination after embedding time', x_destination.shape)

            # print('num nans in x_destination 4', torch.isnan(x_destination).sum())


        if self.use_trip_id:
            n_obs_x_trip_id, seq_len_x_trip_id, n_vars_x_trip_id = x_trip_id.shape
            x_trip_id = x_trip_id.view(n_obs_x_trip_id * seq_len_x_trip_id, n_vars_x_trip_id)
            x_trip_id = self.embedding_mlp_trip_id(x_trip_id)
            x_trip_id = x_trip_id.view(n_obs_x_trip_id, seq_len_x_trip_id, self.hidden_dim)

            if self.use_gfs or self.rel_distance or self.time or self.use_era5:
                x_destination = torch.cat((x_destination, x_trip_id), dim=2)
            else:
                x_destination = x_trip_id

        if self.use_pt_values:
            n_obs_x_pt_values, seq_len_x_pt_values, n_vars_x_pt_values = x_pt_values.shape
            x_pt_values = x_pt_values.view(n_obs_x_pt_values * seq_len_x_pt_values, n_vars_x_pt_values)
            x_pt_values = self.embedding_mlp_pt_values(x_pt_values)
            x_pt_values = x_pt_values.view(n_obs_x_pt_values, seq_len_x_pt_values, self.hidden_dim)

            if self.use_gfs or self.rel_distance or self.time or self.use_era5 or self.use_trip_id:
                x_destination = torch.cat((x_destination, x_pt_values), dim=2)
            else:
                x_destination = x_pt_values

        if self.use_close_unused:

            n_obs_x_close_unused, seq_len_x_close_unused, n_vars_x_close_unused = (
                x_close_unused.shape
            )
            # print('x_close_unused', x_close_unused.shape)
            x_close_unused = x_close_unused.view(
                n_obs_x_close_unused * seq_len_x_close_unused, n_vars_x_close_unused
            )
            x_close_unused = self.embedding_mlp(x_close_unused)

            x_close_unused = x_close_unused.view(
                n_obs_x_close_unused, seq_len_x_close_unused, self.hidden_dim
            )

            (
                n_obs_x_close_unused_gfs,
                seq_len_x_close_unused_gfs,
                n_vars_x_close_unused_gfs,
            ) = x_close_unused_gfs.shape
            x_close_unused_gfs = x_close_unused_gfs.view(
                n_obs_x_close_unused_gfs * seq_len_x_close_unused_gfs,
                n_vars_x_close_unused_gfs,
            )
            x_close_unused_gfs = self.embedding_mlp_gfs(x_close_unused_gfs)

            # print('num nans in x_close_unused_gfs', torch.isnan(x_close_unused_gfs).sum())

            x_close_unused_gfs = x_close_unused_gfs.view(
                n_obs_x_close_unused_gfs, seq_len_x_close_unused_gfs, self.hidden_dim
            )

            if self.global_position_embedding == 'global':
                n_obs_x_close_unused_positions, seq_len_x_close_unused_positions, n_vars_x_close_unused_positions = (
                    x_close_unused_positions.shape
                )
                x_close_unused_positions = x_close_unused_positions.view(
                    n_obs_x_close_unused_positions * seq_len_x_close_unused_positions, n_vars_x_close_unused_positions
                )
                x_close_unused_positions = self.pos_E(x_close_unused_positions)
                x_close_unused_positions = x_close_unused_positions.view(
                    n_obs_x_close_unused_positions, seq_len_x_close_unused_positions, self.hidden_dim
                )
                pos_embedded_close_unused = x_close_unused_positions

            elif self.global_position_embedding == 'both':

                n_obs_x_close_unused_positions, seq_len_x_close_unused_positions, n_vars_x_close_unused_positions = (
                    x_close_unused_positions.shape
                )
                # print('time after embedding global position', time.time() - start_time)
                x_close_unused_positions = x_close_unused_positions.view(
                    n_obs_x_close_unused_positions * seq_len_x_close_unused_positions, n_vars_x_close_unused_positions
                )
                # print('time after reshaping global position', time.time() - start_time)
                x_close_unused_positions = self.pos_E(x_close_unused_positions)
                # print('time after applying pos_E to global position', time.time() - start_time)
                x_close_unused_positions = x_close_unused_positions.view(
                    n_obs_x_close_unused_positions, seq_len_x_close_unused_positions, self.hidden_dim
                )
                # print('time after reshaping global position', time.time() - start_time)
                n_obs_x_close_unused_distance, seq_len_x_close_unused_distance, n_vars_x_close_unused_distance = (
                    x_close_unused_distance.shape
                )
                # print('time after embedding distance', time.time() - start_time)
                x_close_unused_distance = x_close_unused_distance.view(
                    n_obs_x_close_unused_distance * seq_len_x_close_unused_distance, n_vars_x_close_unused_distance
                )
                # print('time after reshaping distance', time.time() - start_time)
                x_close_unused_distance = self.embedding_mlp_distance(x_close_unused_distance)
                # print('time after applying embedding_mlp_distance', time.time() - start_time)
                x_close_unused_distance = x_close_unused_distance.view(
                    n_obs_x_close_unused_distance,
                    seq_len_x_close_unused_distance,
                    self.hidden_dim,
                )
                # print('time after reshaping distance', time.time() - start_time)
                pos_embedded_close_unused = torch.cat((x_close_unused_positions, x_close_unused_distance), dim=2)
                # print('time after concatenating global position and distance', time.time() - start_time)
                # print('Using both global position and distance embedding for close unused')
            else:

                (
                    n_obs_x_close_unused_distance,
                    seq_len_x_close_unused_distance,
                    n_vars_x_close_unused_distance,
                ) = x_close_unused_distance.shape
                x_close_unused_distance = x_close_unused_distance.view(
                    n_obs_x_close_unused_distance * seq_len_x_close_unused_distance,
                    n_vars_x_close_unused_distance,
                )
                x_close_unused_distance = self.embedding_mlp_distance(
                    x_close_unused_distance
                )

                x_close_unused_distance = x_close_unused_distance.view(
                    n_obs_x_close_unused_distance,
                    seq_len_x_close_unused_distance,
                    self.hidden_dim,
                )

                pos_embedded_close_unused = x_close_unused_distance

                # print('num nans in x_close_unused_distance', torch.isnan(x_close_unused_distance).sum())


            if self.absolute_time_embedding == 'absolute':
                (
                    n_obs_x_close_unused_time_absolute,
                    seq_len_x_close_unused_time_absolute,
                    n_vars_x_close_unused_time_absolute,
                ) = x_close_unused_time_absolute.shape
                x_close_unused_time_absolute = x_close_unused_time_absolute.view(
                    n_obs_x_close_unused_time_absolute * seq_len_x_close_unused_time_absolute,
                    n_vars_x_close_unused_time_absolute,
                )
                x_close_unused_time_absolute = self.embedding_mlp_time_absolute(
                    x_close_unused_time_absolute
                )
                x_close_unused_time_absolute = x_close_unused_time_absolute.view(
                    n_obs_x_close_unused_time_absolute,
                    seq_len_x_close_unused_time_absolute,
                    self.hidden_dim,
                )
                x_close_unused_time = x_close_unused_time_absolute

            elif self.absolute_time_embedding == 'both':
                (
                    n_obs_x_close_unused_time_absolute,
                    seq_len_x_close_unused_time_absolute,
                    n_vars_x_close_unused_time_absolute,
                ) = x_close_unused_time_absolute.shape
                # print('time after embedding absolute time', time.time() - start_time)
                x_close_unused_time_absolute = x_close_unused_time_absolute.view(
                    n_obs_x_close_unused_time_absolute * seq_len_x_close_unused_time_absolute,
                    n_vars_x_close_unused_time_absolute,
                )
                # print('time after reshaping absolute time', time.time() - start_time)
                x_close_unused_time_absolute = self.embedding_mlp_time_absolute(
                    x_close_unused_time_absolute
                )
                # print('time after applying embedding_mlp_time_absolute', time.time() - start_time)
                x_close_unused_time_absolute = x_close_unused_time_absolute.view(
                    n_obs_x_close_unused_time_absolute,
                    seq_len_x_close_unused_time_absolute,
                    self.hidden_dim,
                )
                # print('time after reshaping absolute time', time.time() - start_time)

                (
                    n_obs_x_close_unused_time_relative,
                    seq_len_x_close_unused_time_relative,
                    n_vars_x_close_unused_time_relative,
                ) = x_close_unused_time_relative.shape
                # print('time after embedding relative time', time.time() - start_time)
                x_close_unused_time_relative = x_close_unused_time_relative.view(
                    n_obs_x_close_unused_time_relative * seq_len_x_close_unused_time_relative,
                    n_vars_x_close_unused_time_relative,
                )
                # print('time after reshaping relative time', time.time() - start_time)
                x_close_unused_time_relative = self.embedding_mlp_time_relative(
                    x_close_unused_time_relative
                )
                # print('time after applying embedding_mlp_time_relative', time.time() - start_time)
                x_close_unused_time_relative = x_close_unused_time_relative.view(
                    n_obs_x_close_unused_time_relative,
                    seq_len_x_close_unused_time_relative,
                    self.hidden_dim,
                )
                # print('time after reshaping relative time', time.time() - start_time)

                x_close_unused_time = torch.cat(
                    (x_close_unused_time_absolute, x_close_unused_time_relative), dim=2
                )
                # print('time after concatenating absolute and relative time', time.time() - start_time)
                # print('Using both absolute and relative time embedding for close unused')
            else:
                (
                    n_obs_x_close_unused_time_relative,
                    seq_len_x_close_unused_time_relative,
                    n_vars_x_close_unused_time_relative,
                ) = x_close_unused_time_relative.shape
                x_close_unused_time_relative = x_close_unused_time_relative.view(
                    n_obs_x_close_unused_time_relative * seq_len_x_close_unused_time_relative,
                    n_vars_x_close_unused_time_relative,
                )
                x_close_unused_time_relative = self.embedding_mlp_time_relative(
                    x_close_unused_time_relative
                )
                x_close_unused_time = x_close_unused_time_relative.view(
                    n_obs_x_close_unused_time_relative,
                    seq_len_x_close_unused_time_relative,
                    self.hidden_dim,
                )


            if self.use_trip_id:
                (
                    n_obs_x_close_unused_trip_id,
                    seq_len_x_close_unused_trip_id,
                    n_vars_x_close_unused_trip_id,
                ) = x_close_unused_trip_id.shape
                x_close_unused_trip_id = x_close_unused_trip_id.view(
                    n_obs_x_close_unused_trip_id * seq_len_x_close_unused_trip_id,
                    n_vars_x_close_unused_trip_id,
                )
                x_close_unused_trip_id = self.embedding_mlp_trip_id(x_close_unused_trip_id)
                x_close_unused_trip_id = x_close_unused_trip_id.view(
                    n_obs_x_close_unused_trip_id,
                    seq_len_x_close_unused_trip_id,
                    self.hidden_dim,
                )


            if self.use_pt_values:
                (
                    n_obs_x_close_unused_pt_values,
                    seq_len_x_close_unused_pt_values,
                    n_vars_x_close_unused_pt_values,
                ) = x_close_unused_pt_values.shape
                x_close_unused_pt_values = x_close_unused_pt_values.view(
                    n_obs_x_close_unused_pt_values * seq_len_x_close_unused_pt_values,
                    n_vars_x_close_unused_pt_values,
                )
                x_close_unused_pt_values = self.embedding_mlp_pt_values(x_close_unused_pt_values)
                x_close_unused_pt_values = x_close_unused_pt_values.view(
                    n_obs_x_close_unused_pt_values,
                    seq_len_x_close_unused_pt_values,
                    self.hidden_dim,
                )



            if self.use_era5:
                (
                    n_obs_x_close_unused_era5_data,
                    seq_len_x_close_unused_era5_data,
                    n_vars_x_close_unused_era5_data,
                ) = x_close_unused_era5_data.shape

                x_close_unused_era5_data = x_close_unused_era5_data.view(
                    n_obs_x_close_unused_era5_data * seq_len_x_close_unused_era5_data,
                    n_vars_x_close_unused_era5_data,
                )
                x_close_unused_era5_data = self.embedding_mlp_era5(x_close_unused_era5_data)

                x_close_unused_era5_data = x_close_unused_era5_data.view(
                    n_obs_x_close_unused_era5_data,
                    seq_len_x_close_unused_era5_data,
                    self.hidden_dim,
                )

                x_close_unused = torch.cat(
                    (
                        x_close_unused,
                        x_close_unused_gfs,
                        x_close_unused_era5_data,
                        pos_embedded_close_unused,
                        x_close_unused_time,
                        x_close_unused_trip_id,
                        x_close_unused_pt_values,
                    ),
                    dim=2,
                )

            else:

                if self.use_trip_id and self.use_pt_values:
                    x_close_unused = torch.cat((x_close_unused, x_close_unused_gfs, pos_embedded_close_unused, x_close_unused_time, x_close_unused_trip_id, x_close_unused_pt_values), dim=2)
                elif self.use_trip_id and not self.use_pt_values:
                    x_close_unused = torch.cat((x_close_unused, x_close_unused_gfs, pos_embedded_close_unused, x_close_unused_time, x_close_unused_trip_id), dim=2)
                elif not self.use_trip_id and self.use_pt_values:
                    x_close_unused = torch.cat((x_close_unused, x_close_unused_gfs, pos_embedded_close_unused, x_close_unused_time, x_close_unused_pt_values), dim=2)
                else:
                    x_close_unused = torch.cat((x_close_unused, x_close_unused_gfs, pos_embedded_close_unused, x_close_unused_time), dim=2)







        x_close_unused = self.reducing_history_mlp(x_close_unused)


        out, _ = self.transformer(x_close_unused, x_close_unused_mask)

        if self.use_gfs or self.rel_distance or self.time or self.use_era5:

            # print('x_destination', x_destination.shape)

            n_obs_x_destination, seq_len_x_destination, n_vars_x_destination = x_destination.shape
            x_destination = x_destination.view(n_obs_x_destination * seq_len_x_destination, n_vars_x_destination)

            x_destination = self.reducing_mlp(x_destination)
            x_destination = x_destination.view(n_obs_x_destination, seq_len_x_destination, self.hidden_dim)
            # print('num nans in x_destination', torch.isnan(x_destination).sum())

            # print('shape mask', x_close_unused_mask.shape)



            out = self.cross_attention(x_destination, out, cross_attn_mask)

        n_obs_out, seq_len_out, n_vars_out = out.shape
        out = out.view(n_obs_out * seq_len_out, n_vars_out)
        # x_destination = x_destination.view(n_obs_out * seq_len_out, n_vars_out)
        # out = out + x_destination
        out = self.head(out)
        # print('num nans in out', torch.isnan(out).sum())
        out = out + x_gfs[:, :2]
        out = out.view(n_obs_out, seq_len_out, 2)

        return out

