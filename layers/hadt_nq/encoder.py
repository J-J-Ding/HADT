"""Explicit encoder construction: the final configuration selects residual MLPs."""
from torch import nn
from layers.hadt_nq.residual_encoder import ResidualTokenBlock


class ResidualMLPEncoder(nn.Sequential):
    """Independent token FFNs; temporal retrieval happens in the decoder.

    Sequential numbering preserves historical checkpoint parameter names.
    """
    def __init__(self, d_model=64, e_layers=2, d_ff=128, dropout=0.2):
        super().__init__(
            *[ResidualTokenBlock(d_model, d_ff, dropout) for _ in range(e_layers)],
            nn.LayerNorm(d_model),
        )


def build_encoder(kind, d_model, n_heads, e_layers, d_ff, dropout, local_kernel=3):
    if kind == 'mlp':
        return ResidualMLPEncoder(d_model, e_layers, d_ff, dropout)
    if kind == 'transformer':
        from layers.hadt_nq.transformer_encoder import TemporalTransformerEncoder
        return TemporalTransformerEncoder(d_model, n_heads, e_layers, d_ff, dropout)
    if kind == 'identity':
        return nn.Identity()
    if kind in ('local', 'dilated'):
        from layers.hadt_nq.local_detail import LocalResidualBlock
        return nn.Sequential(*[
            LocalResidualBlock(d_model, d_ff, dropout, local_kernel,
                               2**i if kind == 'dilated' else 1)
            for i in range(e_layers)
        ], nn.LayerNorm(d_model))
    raise ValueError(f'Unknown encoder_kind: {kind}')
