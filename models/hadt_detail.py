"""Compatibility entry for historical detail-search configurations.

The encoder, decoder, output head and historical correction now live in HADTNQ.
Only the experimental nonuniform reference grid is specialized here.
"""
from models.hadt_nq import HADTNQ
from layers.hadt_nq.local_detail import RecentGridAttention


class DetailHADTNQ(HADTNQ):
    def __init__(self, encoder_kind='mlp', local_kernel=3, grid_power=1.0,
                 median_skip='none', skip_dropout=0.0, **kwargs):
        super().__init__(encoder_kind=encoder_kind, local_kernel=local_kernel,
                         median_skip=median_skip, skip_dropout=skip_dropout, **kwargs)
        width = self.d_model
        drop = kwargs.get('dropout', 0.1)
        if grid_power!=1:
            old=self.decoder
            decoder=RecentGridAttention(grid_power=grid_power,d_model=width,n_heads=old.n_heads,
                n_points=old.n_points,max_horizon=old.horizon_embedding.num_embeddings,
                max_offset=old.max_offset,horizon_chunk_size=old.horizon_chunk_size,
                dropout=drop,gradient_checkpointing=old.gradient_checkpointing)
            decoder.load_state_dict(old.state_dict());self.decoder=decoder
        self.model_name = 'hadt_detail'
        self.output_mode = 'quantile'
