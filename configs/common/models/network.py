import torch.nn as nn


from lib.config import LazyCall


from lib.models.network import CMGF_REC
from lib.models.backbones import CspDarkNet
from lib.models.heads import CoordinateAwareHead
from lib.models.language_encoders import LSTM_SA


from lib.layers.fusion_layer import CrossModalGatedFusion, MultiScaleFusion, GaranAttention

model = LazyCall(CMGF_REC)(
    visual_backbone=LazyCall(CspDarkNet)(
        pretrained=False,
        pretrained_weight_path="./data/weights/cspdarknet_coco.pth",
        freeze_backbone=True,
        multi_scale_outputs=True,
    ),
    language_encoder=LazyCall(LSTM_SA)(
        depth=1,
        hidden_size=512,
        num_heads=8,
        ffn_size=2048,
        flat_glimpses=1,
        word_embed_size=300,
        dropout_rate=0.1,
        freeze_embedding=True,
        use_glove=True,
    ),

    multi_scale_module=LazyCall(MultiScaleFusion)(
        v_planes=(512, 512, 512),
        scaled=True
    ),

    cmgf_module=LazyCall(nn.ModuleList)(
        modules=[
            LazyCall(CrossModalGatedFusion)(v_dim=256, l_dim=512, hidden_dim=512),
            LazyCall(CrossModalGatedFusion)(v_dim=512, l_dim=512, hidden_dim=512),
            LazyCall(CrossModalGatedFusion)(v_dim=1024, l_dim=512, hidden_dim=512),
        ]
    ),

    attention_module=LazyCall(GaranAttention)(
        d_q=512,
        d_v=512
    ),

    head_module=LazyCall(CoordinateAwareHead)(
        label_smooth=0.,
        num_classes=0,
        width=1.0,
        strides=[32, ],
        in_channels=[512, ],
        act="silu",
        depthwise=False
    )
)