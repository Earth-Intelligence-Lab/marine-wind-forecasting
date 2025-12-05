from torch import nn

from models.locationencoder import pe as PE
from models.locationencoder import nn as NN


def get_positional_encoding(name, hparams=None):
    if name == "direct":
        return PE.Direct()
    elif name == "cartesian3d":
        return PE.Cartesian3D()
    elif name == "sphericalharmonics":

        # default to analytic
        if "harmonics_calculation" not in hparams.keys():
            hparams["harmonics_calculation"] = "analytic"

        if "harmonics_calculation" in hparams.keys() and hparams['harmonics_calculation'] == "discretized":
            return PE.DiscretizedSphericalHarmonics(legendre_polys=hparams['legendre_polys'])
        else:
            return PE.SphericalHarmonics(legendre_polys=hparams['legendre_polys'],
                                         harmonics_calculation=hparams['harmonics_calculation'])
    elif name == "theory":
        return PE.Theory(min_radius=hparams['min_radius'],
                         max_radius=hparams['max_radius'],
                         frequency_num=hparams['frequency_num'])
    elif name == "wrap":
        return PE.Wrap()
    elif name in ["grid", "spherec", "spherecplus", "spherem", "spheremplus"]:
        return PE.GridAndSphere(min_radius=hparams['min_radius'],
                                max_radius=hparams['max_radius'],
                                frequency_num=hparams['frequency_num'],
                                name=name)
    else:
        raise ValueError(f"{name} not a known positional encoding.")


def get_neural_network(name, input_dim, hparams=None):
    if name == "linear":
        return nn.Linear(input_dim, hparams['num_classes'])
    elif name == "siren":
        return NN.SirenNet(
            dim_in=input_dim,
            dim_hidden=hparams['dim_hidden'],
            num_layers=hparams['num_layers'],
            dim_out=hparams['num_classes'],
            dropout=hparams['dropout'] if "dropout" in hparams.keys() else False
        )
    elif name == "fcnet":
        return NN.FCNet(
            num_inputs=input_dim,
            num_classes=hparams['num_classes'],
            dim_hidden=hparams['dim_hidden']
        )
    else:
        raise ValueError(f"{name} not a known neural networks.")


def get_param(hparams, key, default=False):
    return hparams[key] if key in hparams.keys() else default


class LocationEncoder(nn.Module):
    def __init__(self, positional_encoding_name, neural_network_name, hparams):
        super().__init__()

        self.positional_encoder = get_positional_encoding(
            positional_encoding_name, hparams
        )
        self.neural_network = get_neural_network(
            neural_network_name,
            input_dim=self.positional_encoder.embedding_dim,
            hparams=hparams
        )

    def forward(self, lonlats):
        embedding = self.positional_encoder(lonlats)
        return self.neural_network(embedding)
