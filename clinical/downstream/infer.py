from torch import nn
import torch
from torch.nn import functional as F
import numpy as np
import os

def create_conv_block(in_channels:int,out_channels:int,kernel_size:int,norm='batch',act='relu',dropout=0,bias=True):
    if norm == 'batch':
        norm_layer = nn.BatchNorm1d(271)
    elif norm == 'layer':
        norm_layer = nn.LayerNorm(271)
    elif norm == 'instance':
        norm_layer = nn.InstanceNorm1d(271)
    else:
        norm_layer = nn.Identity()
    if act == 'relu':
        act_layer = nn.ReLU()
    elif act == 'leaky_relu':
        act_layer = nn.LeakyReLU(0.33)
    elif act =='elu':
        act_layer = nn.ELU()
    else:
        act_layer = nn.Identity()
    if dropout>0:
        dropout_layer = nn.Dropout(dropout)
    else:
        dropout_layer = nn.Identity()

    return nn.Sequential(
        nn.Conv1d(in_channels,out_channels,kernel_size,bias=bias),
        norm_layer,
        act_layer,
        dropout_layer
    )
class BasicCNN(nn.Module):
    def __init__(self,layers,roi_num,kernel_size:int,norm='batch',act='relu',dropout=0,bias=True):
        super(BasicCNN, self).__init__()
        self.layers = layers
        self.kernel_size = kernel_size
        self.norm = norm
        self.act = act
        self.dropout = dropout
        self.bias = bias
        self.conv = nn.ModuleList()
        for i in range(1,len(layers)):
            self.conv.append(
                create_conv_block(layers[i-1],layers[i],kernel_size,norm,act,dropout,bias)
            )
        self.funsion = nn.Linear(layers[-1]*roi_num,2048)
    def forward(self,x):
        b, _ = x.shape
        zeros_tensor = torch.ones(b, 271, 271, device=x.device).float()
        triu_indices = torch.triu_indices(271, 271, offset=1)
        zeros_tensor[:, triu_indices[0], triu_indices[1]] = x
        zeros_tensor = zeros_tensor + zeros_tensor.transpose(1, 2)
        x = zeros_tensor

        for conv in self.conv:
            x = conv(x)
        #x = x.transpose(1, 2)
        x = x.view(b,-1)
        x = self.funsion(x)
        return x
    def features(self,x):
        b, _ = x.shape
        zeros_tensor = torch.ones(b, 271, 271, device=x.device).float()
        triu_indices = torch.triu_indices(271, 271, offset=1)
        zeros_tensor[:, triu_indices[0], triu_indices[1]] = x
        zeros_tensor = zeros_tensor + zeros_tensor.transpose(1, 2)
        x = zeros_tensor

        for conv in self.conv:
            x = conv(x)
            
        embedding = x.view(b,-1)
        embedding2 = self.funsion(embedding)
        return torch.cat([embedding,embedding2],dim=1)

class Rebuild(nn.Module):
    def __init__(self, hidden,output):
        super(Rebuild, self).__init__()
        self.hidden = hidden
        self.output = output
        self.fc = nn.Sequential(
            nn.Linear(hidden,5120),
            nn.BatchNorm1d(5120),
            nn.LeakyReLU(),
            nn.Linear(5120,output),
            nn.Tanh()
        )
    def forward(self,x):
        x = self.fc(x)
        return x


class DownStream(nn.Module):
    def __init__(self,input,hidden,dropout=0,bias=True):
        super(DownStream, self).__init__()
        self.share_embedding = nn.Sequential(
            nn.Linear(input,hidden,bias=bias),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.LeakyReLU(),
        )
        self.regress_head = nn.Linear(hidden,1)
        self.gender_head = nn.Linear(hidden,1)
    def forward(self,x):
        x = self.share_embedding(x)
        regress = self.regress_head(x)
        gender = self.gender_head(x)
        
        return regress,gender 
    def features(self,x):
        return self.share_embedding(x)
    
class Model(nn.Module):
    def __init__(self,encoder,downstream,rebuild):
        super(Model, self).__init__()
        self.encoder = encoder
        self.downstream = downstream
        self.rebuild = rebuild
    def forward(self,x):
        features = self.encoder(x)
        features2 = self.encoder.features(x)
        age,gender = self.downstream(features2)
        rebuild = self.rebuild(features2)
        return features,age,gender,rebuild

DownStream_config = {
    'ukb':23,
    'hcpd':59,   
    'hcp':39,
    'hbn':20,
    'gsp':7,
    'camcan':0,
    'chcp':20,
    'hcpep':9,
} 
    
class Infer:
    def __init__(self,ckpt_path):
        layers = [
                271,
                512,
                256,
                128,
                64
            ]
        self.device = 'cpu'
        contrastive_model = BasicCNN(layers,271,1,'layer','elu',0.3,True).to(self.device)
        downstream_model = DownStream(271*64+2048,1024) 
        rebuild_model = Rebuild(271*64+2048,36585) 
        self.model = Model(contrastive_model,downstream_model,rebuild_model)
        self.model.load_state_dict(torch.load(ckpt_path,map_location=self.device))
        self.model.eval()

    def infer(self,x):
        with torch.no_grad():
            # check numpy 
            if isinstance(x,np.ndarray):
                x = torch.from_numpy(x).to(self.device).float()
            feature1 = self.model.encoder.features(x)
            feature_01 = F.normalize(feature1[:,:-2048], p=2, dim=1)
            feature_11 = F.normalize(feature1[:,-2048:], p=2, dim=1)
            feature_02 = self.model.downstream.share_embedding(feature1)
            age,gender = self.model.downstream(feature1)
            feature_02 = F.normalize(feature_02, p=2, dim=1)
            return torch.cat([feature_01,feature_11,feature_02],dim=1).cpu().numpy(),age.cpu().numpy(),gender.cpu().numpy()

class Inferv2:
    def __init__(self,dataset_name):
        self.device = 'cpu'
        layers = [
                271,
                512,
                256,
                128,
                64
            ]
        contrastive_model = BasicCNN(layers,271,1,'layer','elu',0.3,True).to(self.device)
        downstream_model = DownStream(271*64+2048,1024)
        rebuild_model = Rebuild(271*64+2048,36585)
        self.model = Model(contrastive_model,downstream_model,rebuild_model)
        if DownStream_config[dataset_name] != 0:
            linear = nn.Sequential(nn.Linear(1024,DownStream_config[dataset_name]))
            self.linear = linear
            linear_path = os.path.join(BACHBONE_PATH2,f"{dataset_name}_ckpt",f'{dataset_name}_best_model.pth')  
            self.linear.load_state_dict(torch.load(linear_path,map_location=self.device))
            self.linear.eval()
        else:
            linear = nn.Identity()
            self.linear = linear
        
        ckpt_path = os.path.join(BACHBONE_PATH2,f"{dataset_name}_ckpt",'best_model.pth')
        self.model.load_state_dict(torch.load(ckpt_path,map_location=self.device))
        self.model.eval()
       
    
    def infer(self,x):
        with torch.no_grad():
            if isinstance(x,np.ndarray):
                x = torch.from_numpy(x).to(self.device).float()
            feature1 = self.model.encoder.features(x)
            feature_01 = F.normalize(feature1[:,:-2048], p=2, dim=1)
            feature_11 = F.normalize(feature1[:,-2048:], p=2, dim=1)
            feature_02 = self.model.downstream.share_embedding(feature1)
            age,gender = self.model.downstream(feature1)
            rebuild = self.model.rebuild(feature1)
            predy = self.linear(feature_02)
            feature_02 = F.normalize(feature_02, p=2, dim=1)
            features = torch.cat([feature_01,feature_11,feature_02],dim=1).cpu().numpy()
            age = age.cpu().numpy()
            gender = gender.cpu().numpy()
            predy = predy.cpu().numpy()
            rebuild = rebuild.cpu().numpy()
        return features,age,gender,predy,rebuild

# BACHBONE_PATH2 = '/localdata/user_data/ghost/data100_home/ghost/Project/pifc_framework/final_train_model_v2'

# BACHBONE_PATH = '/localdata/user_data/ghost/data100_home/ghost/Project/pifc_framework/basic_trainning'

# BACKBONE_CONfIG = {
#     "hcp":os.path.join(BACHBONE_PATH,'hcp_ckpt','best_model.pth'),
#     'hcpd':os.path.join(BACHBONE_PATH,'hcpd_ckpt','best_model.pth'),
#     'ukb':os.path.join(BACHBONE_PATH,'ukb_ckpt','best_model.pth'),
#     'hbn':os.path.join(BACHBONE_PATH,'hbn_ckpt','best_model.pth'),
#     'camcan':os.path.join(BACHBONE_PATH,'camcan_ckpt','best_model.pth'),
#     'gsp':os.path.join(BACHBONE_PATH,'gsp_ckpt','best_model.pth'),
#     'chcp':os.path.join(BACHBONE_PATH,'chcp_ckpt','best_model.pth'),
#     'hcpep':os.path.join(BACHBONE_PATH,'hcpep_ckpt','best_model.pth'),
# }

# BACHBONE_PATHv2 = '/localdata/user_data/ghost/data100_home/ghost/Project/pifc_framework/new_idea/basic_tranning'
# BACKBONE_CONfIGv2 = {
#     "hcp":os.path.join(BACHBONE_PATHv2,'hcp_ckpt','best_model.pth'),
#     # 'hcpd':os.path.join(BACHBONE_PATHv2,'hcpd_ckpt','best_model.pth'),
#     # 'ukb':os.path.join(BACHBONE_PATHv2,'ukb_ckpt','best_model.pth'),
#     # 'hbn':os.path.join(BACHBONE_PATHv2,'hbn_ckpt','best_model.pth'),
#     # 'camcan':os.path.join(BACHBONE_PATHv2,'camcan_ckpt','best_model.pth'),
#     # 'gsp':os.path.join(BACHBONE_PATHv2,'gsp_ckpt','best_model.pth'),
#     # 'chcp':os.path.join(BACHBONE_PATHv2,'chcp_ckpt','best_model.pth'),
#     # 'hcpep':os.path.join(BACHBONE_PATHv2,'hcpep_ckpt','best_model.pth'),
# }