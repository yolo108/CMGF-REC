import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CrossModalGatedFusion(nn.Module):
    def __init__(self, v_dim, l_dim, hidden_dim=512):
        super(CrossModalGatedFusion, self).__init__()

        self.channel_gate_fc = nn.Sequential(
            nn.Linear(l_dim, v_dim),
            nn.Sigmoid()
        )

        self.spatial_gate_net = nn.Sequential(
            nn.Conv2d(v_dim + l_dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1)
        )

        nn.init.constant_(self.spatial_gate_net[-1].bias, 3.0)

    def forward(self, x, y):
        b, c, h, w = x.size()

        c_gate = self.channel_gate_fc(y).view(b, c, 1, 1)
        x_cal = x * c_gate

        y_spatial = y.view(b, -1, 1, 1).expand(-1, -1, h, w)

        cat_feat = torch.cat([x_cal, y_spatial], dim=1)

        s_mask = torch.sigmoid(self.spatial_gate_net(cat_feat))

        out = x + (x_cal * s_mask)

        return out


class CollectDiffuseAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout_c = nn.Dropout(attn_dropout)
        self.dropout_d = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, kc, kd, v, mask=None):
        attn_col = torch.bmm(q, kc.transpose(1, 2))
        attn_col_logit = attn_col / self.temperature
        attn_col = self.softmax(attn_col_logit)
        attn_col = self.dropout_c(attn_col)
        attn = torch.bmm(attn_col, v)

        attn_dif = torch.bmm(kd, q.transpose(1, 2))
        attn_dif_logit = attn_dif / self.temperature
        attn_dif = torch.sigmoid(attn_dif_logit)
        attn_dif = self.dropout_d(attn_dif)
        output = torch.bmm(attn_dif, attn)

        return output, attn_col_logit.squeeze(1)


class GaranAttention(nn.Module):
    def __init__(self, d_q, d_v, n_head=2, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_o = d_v
        d_o = d_v

        self.w_qs = nn.Linear(d_q, d_o)
        self.w_kc = nn.Conv2d(d_v, d_o, 1)
        self.w_kd = nn.Conv2d(d_v, d_o, 1)
        self.w_vs = nn.Conv2d(d_v, d_o, 1)
        self.w_m = nn.Conv2d(d_o, 1, 3, 1, padding=1)
        self.w_o = nn.Conv2d(d_o, d_o, 1)

        self.attention = CollectDiffuseAttention(temperature=math.sqrt(d_o // n_head))
        self.layer_norm = nn.BatchNorm2d(d_o)
        self.layer_acti = nn.LeakyReLU(0.1, inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, v, mask=None):
        sz_b, c_q = q.size()
        sz_b, c_v, h_v, w_v = v.size()
        residual = v
        n_head = self.n_head
        d_head = self.d_o // n_head

        q_proj = self.w_qs(q).view(sz_b, n_head, 1, d_head)
        kc = self.w_kc(v).view(sz_b, n_head, d_head, h_v * w_v)
        kd = self.w_kd(v).view(sz_b, n_head, d_head, h_v * w_v)
        v_proj = self.w_vs(v).view(sz_b, n_head, d_head, h_v * w_v)

        q_proj = q_proj.view(-1, 1, d_head)
        kc = kc.permute(0, 1, 3, 2).contiguous().view(-1, h_v * w_v, d_head)
        kd = kd.permute(0, 1, 3, 2).contiguous().view(-1, h_v * w_v, d_head)
        v_proj = v_proj.permute(0, 1, 3, 2).contiguous().view(-1, h_v * w_v, d_head)

        output, m_attn = self.attention(q_proj, kc, kd, v_proj)

        output = output.view(sz_b, n_head, h_v, w_v, d_head)
        output = output.permute(0, 1, 4, 3, 2).contiguous().view(sz_b, -1, h_v, w_v)

        output = self.w_o(output)
        output = self.layer_norm(output)
        output = output + residual
        output = self.layer_acti(output)

        return output, None, output


class MultiScaleFusion(nn.Module):
    def __init__(self, v_planes=[256, 512, 1024], hiden_planes=512, scaled=True):
        super().__init__()

        self.up_modules = nn.ModuleList([
            nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor=2) if scaled else nn.Identity(),
                BasicConv(v_planes[-2] + hiden_planes // 2, hiden_planes // 2, kernel_size=1),
                BasicConv(hiden_planes // 2, hiden_planes // 2, kernel_size=3),
            ),
            nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor=2) if scaled else nn.Identity(),
                BasicConv(v_planes[-1], hiden_planes // 2, kernel_size=1),
                BasicConv(hiden_planes // 2, hiden_planes // 2, kernel_size=3)
            )
        ])

        self.down_modules = nn.ModuleList([
            nn.Sequential(
                nn.AvgPool2d(2, 2) if scaled else nn.Identity(),
                BasicConv(hiden_planes // 2 + v_planes[0], hiden_planes // 2, kernel_size=1),
                BasicConv(hiden_planes // 2, hiden_planes // 2, kernel_size=3),
            ),
            nn.Sequential(
                nn.AvgPool2d(2, 2) if scaled else nn.Identity(),
                BasicConv(hiden_planes + v_planes[1], hiden_planes // 2, kernel_size=1),
                BasicConv(hiden_planes // 2, hiden_planes // 2, kernel_size=3),
            )
        ])

        self.top_proj = BasicConv(v_planes[-1] + hiden_planes // 2, hiden_planes, kernel_size=1)
        self.mid_proj = BasicConv(v_planes[1] + hiden_planes, hiden_planes, kernel_size=1)
        self.bot_proj = BasicConv(v_planes[0] + hiden_planes // 2, hiden_planes, kernel_size=1)

    def forward(self, x):
        l, m, s = x

        m = torch.cat([self.up_modules[1](s), m], 1)
        l = torch.cat([self.up_modules[0](m), l], 1)

        m = torch.cat([self.down_modules[0](l), m], 1)
        s = torch.cat([self.down_modules[1](m), s], 1)

        top_feat = self.top_proj(s)
        mid_feat = self.mid_proj(m)
        bot_feat = self.bot_proj(l)

        return [bot_feat, mid_feat, top_feat]