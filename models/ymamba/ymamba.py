# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import torch.nn as nn
import torch 
from functools import partial

from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from mamba_ssm import Mamba
import torch.nn.functional as F 

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]

            return x

class MambaLayer(nn.Module):
    def __init__(self, dim, d_state = 16, d_conv = 4, expand = 2, num_slices=None):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
                d_model=dim, # Model dimension d_model
                d_state=d_state,  # SSM state expansion factor
                d_conv=d_conv,    # Local convolution width
                expand=expand,    # Block expansion factor
                # bimamba_type="v3",
                # nslices=num_slices,
        )
    
    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = x
        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
        out = out + x_skip
        
        return out
    
class MlpChannel(nn.Module):
    def __init__(self,hidden_size, mlp_dim, ):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

class GSC(nn.Module):
    def __init__(self, in_channles) -> None:
        super().__init__()

        self.proj = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_channles)
        self.nonliner = nn.ReLU()

        self.proj2 = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(in_channles)
        self.nonliner2 = nn.ReLU()

        self.proj3 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(in_channles)
        self.nonliner3 = nn.ReLU()

        self.proj4 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(in_channles)
        self.nonliner4 = nn.ReLU()

    def forward(self, x):

        x_residual = x 

        x1 = self.proj(x)
        x1 = self.norm(x1)
        x1 = self.nonliner(x1)

        x1 = self.proj2(x1)
        x1 = self.norm2(x1)
        x1 = self.nonliner2(x1)

        x2 = self.proj3(x)
        x2 = self.norm3(x2)
        x2 = self.nonliner3(x2)

        x = x1 + x2
        x = self.proj4(x)
        x = self.norm4(x)
        x = self.nonliner4(x)
        
        return x + x_residual

class MambaEncoder(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3]):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
              nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
              )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                # LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        self.gscs = nn.ModuleList()
        num_slices_list = [64, 32, 16, 8]
        cur = 0
        for i in range(4):
            gsc = GSC(dims[i])

            stage = nn.Sequential(
                *[MambaLayer(dim=dims[i], num_slices=num_slices_list[i]) for j in range(depths[i])]
            )

            self.stages.append(stage)
            self.gscs.append(gsc)
            cur += depths[i]

        self.out_indices = out_indices

        self.mlps = nn.ModuleList()
        for i_layer in range(4):
            layer = nn.InstanceNorm3d(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)
            self.mlps.append(MlpChannel(dims[i_layer], 2 * dims[i_layer]))

    def forward_features(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)

            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                x_out = self.mlps[i](x_out)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x

class ClassifierMambaV1(nn.Module):  
    def __init__(self, in_chans=1, num_classes=1, depths=[2, 2, 2, 2],   
                 feat_size=[48, 96, 192, 384], drop_path_rate=0, layer_scale_init_value=1e-6,   
                 hidden_size: int = 768, norm_name="instance", conv_block: bool = True,   
                 res_block: bool = True, spatial_dims=3, dropout_rate=0.2) -> None:  
        super().__init__()  

        # 基础参数设置  
        self.hidden_size = hidden_size  
        self.in_chans = in_chans  
        self.num_classes = num_classes  # 对于二分类使用单通道输出  
        self.depths = depths  
        self.drop_path_rate = drop_path_rate  
        self.feat_size = feat_size  
        self.layer_scale_init_value = layer_scale_init_value  
        self.spatial_dims = spatial_dims  

        # 特征提取器  
        self.vit = MambaEncoder(in_chans, depths=depths, dims=feat_size, drop_path_rate=drop_path_rate, layer_scale_init_value=layer_scale_init_value)  

        # 共享的基础编码块  
        self.encoder1 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.in_chans, out_channels=self.feat_size[0], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)  
        self.encoder2 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[0], out_channels=self.feat_size[1], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)  
        self.encoder3 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[1], out_channels=self.feat_size[2], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)  
        self.encoder4 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[2], out_channels=self.feat_size[3], kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)  
        self.encoder5 = UnetrBasicBlock(spatial_dims=spatial_dims, in_channels=self.feat_size[3], out_channels=self.hidden_size, kernel_size=3, stride=1, norm_name=norm_name, res_block=res_block)  

        # 全局池化层  
        self.global_pool = nn.AdaptiveAvgPool3d(1) if spatial_dims == 3 else nn.AdaptiveAvgPool2d(1)  
        
        # 分类头 - 单输出通道  
        self.classifier = nn.Sequential(  
            nn.Flatten(),  
            nn.Linear(self.hidden_size, 512),  
            nn.ReLU(inplace=True),  
            nn.Dropout(dropout_rate),  
            nn.Linear(512, 256),  
            nn.ReLU(inplace=True),  
            nn.Dropout(dropout_rate),  
            nn.Linear(256, self.num_classes)  
        )  
        
        # Sigmoid激活函数用于二分类  
        self.sigmoid = nn.Sigmoid()  

    def forward(self, x_in):  
        # 获取编码器特征  
        outs = self.vit(x_in)  
        
        # 共享编码器前向传播  
        enc1 = self.encoder1(x_in)  
        x2 = outs[0]  
        enc2 = self.encoder2(x2)  
        x3 = outs[1]  
        enc3 = self.encoder3(x3)  
        x4 = outs[2]  
        enc4 = self.encoder4(x4)  
        enc_hidden = self.encoder5(outs[3])  

        # 全局池化  
        pooled_features = self.global_pool(enc_hidden)  
        
        # 分类预测  
        logits = self.classifier(pooled_features)  
        
        # # 如果是训练模式，返回原始logits供BCEWithLogitsLoss使用  
        # # 否则对于测试/推理，返回sigmoid激活后的概率  
        # if not self.training:  
        # probs = self.sigmoid(logits)  
        # return probs  
        
        return logits  
    

class ResConvClassifier(nn.Module):  
    def __init__(self, in_chans=1, num_classes=1, base_filters=32,   
                 spatial_dims=3, dropout_rate=0.3):  
        super().__init__()  
        
        # 根据空间维度选择合适的层  
        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d  
        BatchNorm = nn.BatchNorm3d if spatial_dims == 3 else nn.BatchNorm2d  
        MaxPool = nn.MaxPool3d if spatial_dims == 3 else nn.MaxPool2d  
        AvgPool = nn.AdaptiveAvgPool3d if spatial_dims == 3 else nn.AdaptiveAvgPool2d  
        
        # 残差块定义  
        class ResBlock(nn.Module):  
            def __init__(self, in_channels, out_channels, stride=1):  
                super().__init__()  
                
                # 主路径  
                self.conv1 = Conv(in_channels, out_channels, 3, stride, 1)  
                self.bn1 = BatchNorm(out_channels)  
                self.conv2 = Conv(out_channels, out_channels, 3, 1, 1)  
                self.bn2 = BatchNorm(out_channels)  
                
                # 跳跃连接  
                self.shortcut = nn.Sequential()  
                if stride != 1 or in_channels != out_channels:  
                    self.shortcut = nn.Sequential(  
                        Conv(in_channels, out_channels, 1, stride, 0),  
                        BatchNorm(out_channels)  
                    )  
                
                self.relu = nn.ReLU(inplace=True)  
                
            def forward(self, x):  
                out = self.relu(self.bn1(self.conv1(x)))  
                out = self.bn2(self.conv2(out))  
                out += self.shortcut(x)  
                out = self.relu(out)  
                return out  
        
        # 初始卷积层  
        self.init_layer = nn.Sequential(  
            Conv(in_chans, base_filters, 7, 2, 3),  
            BatchNorm(base_filters),  
            nn.ReLU(inplace=True),  
            MaxPool(kernel_size=3, stride=2, padding=1)  
        )  
        
        # 残差层  
        self.layer1 = nn.Sequential(  
            ResBlock(base_filters, base_filters),  
            ResBlock(base_filters, base_filters)  
        )  
        
        self.layer2 = nn.Sequential(  
            ResBlock(base_filters, base_filters*2, 2),  
            ResBlock(base_filters*2, base_filters*2)  
        )  
        
        self.layer3 = nn.Sequential(  
            ResBlock(base_filters*2, base_filters*4, 2),  
            ResBlock(base_filters*4, base_filters*4)  
        )  
        
        self.layer4 = nn.Sequential(  
            ResBlock(base_filters*4, base_filters*8, 2),  
            ResBlock(base_filters*8, base_filters*8)  
        )  
        
        # 全局池化层  
        self.avgpool = AvgPool(1)  
        
        # 分类头  
        self.classifier = nn.Sequential(  
            nn.Flatten(),  
            nn.Dropout(dropout_rate),  
            nn.Linear(base_filters*8, 512),  
            nn.ReLU(inplace=True),  
            nn.Dropout(dropout_rate),  
            nn.Linear(512, num_classes)  
        )  

        # 初始化权重  
        for m in self.modules():  
            if isinstance(m, (nn.Conv3d, nn.Conv2d)):  
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d)):  
                nn.init.constant_(m.weight, 1)  
                nn.init.constant_(m.bias, 0)  
    
    def forward(self, x):  
        # 特征提取  
        x = self.init_layer(x)  
        x = self.layer1(x)  
        x = self.layer2(x)  
        x = self.layer3(x)  
        x = self.layer4(x)  
        
        # 全局池化  
        x = self.avgpool(x)  
        
        # 分类  
        x = self.classifier(x)  
        
        return x  


class SimpleClassifierMamba(nn.Module):  
    def __init__(self, in_chans=1, num_classes=1, depths=[1, 1, 1, 1],  
                 feat_size=[32, 64, 128, 256], drop_path_rate=0,  
                 spatial_dims=3, dropout_rate=0.3):  
        super().__init__()  
        
        # 简化的特征提取器(只保留一种)  
        self.vit = MambaEncoder(in_chans, depths=depths, dims=feat_size,   
                               drop_path_rate=drop_path_rate)  
        
        # 全局池化  
        self.global_pool = nn.AdaptiveAvgPool3d(1) if spatial_dims == 3 else nn.AdaptiveAvgPool2d(1)  
        
        # 修改后的分类头 - 移除BatchNorm，使用LayerNorm替代(对批次大小不敏感)  
        self.classifier = nn.Sequential(  
            nn.Flatten(),  
            nn.Linear(feat_size[-1], 256),  
            nn.LayerNorm(256),  # 替换BatchNorm为LayerNorm  
            nn.ReLU(inplace=True),  
            nn.Dropout(dropout_rate),  
            nn.Linear(256, num_classes)  
        )  

    def forward(self, x_in):  
        # 特征提取  
        outs = self.vit(x_in)  
        # 使用最后一层输出  
        features = outs[-1]  
        # 全局池化  
        pooled = self.global_pool(features)  
        # 分类  
        logits = self.classifier(pooled)  
        
        return logits  