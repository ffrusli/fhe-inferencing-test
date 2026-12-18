"""Pytorch Models"""

# <<<<<<<<<<<<<<< ORIGINAL >>>>>>>>>>>>>>>>>>

# #LeNet5 model
# class LeNet5(nn.ModuleList):
#     #the model scheme is present in the thesis

#     def __init__(self, dataset_name = "mnist"):
#         super(LeNet5, self).__init__()
#         if dataset_name == "cifar10":
#             self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5, stride=1)
#         elif dataset_name == "mnist" or dataset_name == "fashion":
#             self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1)
#         else:
#             print("Dataset error")
#         self.act1 = nn.ReLU()
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
#         self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
#         self.act2 = nn.ReLU()
#         self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
#         self.flat = nn.Flatten()
#         if dataset_name == "cifar10":
#             self.lin1 = nn.Linear(16 * 5 * 5, 120)
#         elif dataset_name == "mnist" or dataset_name == "fashion":
#             self.lin1 = nn.Linear(16 * 4 * 4, 120)
#         else:
#             print("Dataset error")
#         self.act3 = nn.ReLU()
#         self.lin2 = nn.Linear(in_features=120, out_features=84)
#         self.act4 = nn.ReLU()
#         self.lin3 = nn.Linear(in_features=84, out_features=10)

#     def forward(self, x):
#         # -------------
#         # INPUT - Convolution 1
#         # -------------
#         x = self.conv1(x)
#         x = self.act1(x)
#         # -------------
#         # LAYER 1 - Pooling 1
#         # -------------
#         x = self.pool1(x)
#         # -------------
#         # LAYER 2 - Convolution 2
#         # -------------
#         x = self.conv2(x)
#         x = self.act2(x)
#         # -------------
#         # LAYER 3 - Pooling 2
#         # -------------
#         x = self.pool2(x)
#         # -------------
#         # LAYER 4 - Flatten
#         # -------------
#         x = self.flat(x)
#         # -------------
#         # LAYER 5 - Linear 1
#         # -------------
#         x = self.lin1(x)
#         x = self.act3(x)
#         # -------------
#         # LAYER 6 - Linear 2
#         # -------------
#         x = self.lin2(x)
#         x = self.act4(x)
#         # -------------
#         # LAYER 7 - Linear 3
#         # -------------
#         x = self.lin3(x)
#         # --------------
#         # OUTPUT LAYER
#         # --------------
#         return x


# """
# #with fashion mnist
# LeNet5(
# (conv1): Conv2d(1, 6, kernel_size=(5, 5), stride=(1, 1))
# (act1): ReLU()
# (pool1): AvgPool2d(kernel_size=2, stride=2, padding=0)
# (conv2): Conv2d(6, 16, kernel_size=(5, 5), stride=(1, 1))
# (act2): ReLU()
# (pool2): AvgPool2d(kernel_size=2, stride=2, padding=0)
# (flat): Flatten(start_dim=1, end_dim=-1)
# (lin): Linear(in_features=256, out_features=120, bias=True)
# (act3): ReLU()
# (lin1): Linear(in_features=120, out_features=84, bias=True)
# (act4): ReLU()
# (lin2): Linear(in_features=84, out_features=10, bias=True)
# )
# """

# # Wrapper Class to SNN Add Spike Counts
# class LIFCellWithSpikeCount(nn.Module):
#     def __init__(self, p):
#         super().__init__()
#         self.lif = LIFCell(p)
#         self.register_buffer('spike_count', torch.tensor(0.))

#     def forward(self, x, state=None):
#         out, new_state = self.lif(x, state)
#         self.spike_count += out.sum() # Count all spikes
#         return out, new_state
    
#     def reset(self):
#         self.spike_count.zero_()


# #SNN without BNTT model
# class SNN_LeNet5(nn.ModuleList):

#     def __init__(self, lifparameters, dataset_name = "mnist"):
#         super(SNN_LeNet5, self).__init__()
#         if dataset_name == "cifar10":
#             self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5, stride=1)
#         elif dataset_name == "mnist" or dataset_name == "fashion":
#             self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1)
#         else:
#             print("Dataset error")
#         self.lif1 = LIFCell(lifparameters)
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
#         self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
#         self.lif2 = LIFCell(lifparameters)
#         self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
#         self.flat = nn.Flatten()
#         if dataset_name == "cifar10":
#             self.lin1 = nn.Linear(16 * 5 * 5, 120)
#         elif dataset_name == "mnist" or dataset_name == "fashion":
#             self.lin1 = nn.Linear(16 * 4 * 4, 120)
#         else:
#             print("Dataset error")
#         self.lif3 = LIFCell(lifparameters)
#         self.lin2 = nn.Linear(in_features=120, out_features=84)
#         self.lif4 = LIFCell(lifparameters)
#         self.lin3 = LILinearCell(84, 10)

#     def forward(self, x):
#         seq_length = x.shape[0]
#         batch_size = x.shape[1]

#         # specify the initial states
#         s0 = s1 = s2 = s3 = so = None

#         voltages = torch.zeros(seq_length, batch_size, 10, device=x.device, dtype=x.dtype)

#         for ts in range(seq_length):
#             z = self.conv1(x[ts, :])
#             z, s0 = self.lif1(z, s0)
#             z = self.pool1(z)
#             z = 20 * self.conv2(z)
#             z, s1 = self.lif2(z, s1)
#             z = self.pool2(z)
#             z = self.flat(z)
#             z = self.lin1(z)
#             z, s2 = self.lif3(z, s2)
#             z = self.lin2(z)
#             z, s3 = self.lif4(z, s3)
#             v, so = self.lin3(torch.nn.functional.relu(z), so)

#             voltages[ts, :, :] = v
#         return voltages


# #BNTT model
# class BNTT(nn.Module):
#     def __init__(self, num_features, num_steps, alpha=0.1, eps=1e-4):
#         super(BNTT, self).__init__()
#         self.num_features = num_features
#         self.num_steps = num_steps
#         self.eps = eps
#         self.alpha = alpha
        
#         self.gamma = nn.Parameter(torch.ones(num_steps, num_features))
#         self.beta = nn.Parameter(torch.zeros(num_steps, num_features))
        
#         self.register_buffer('running_mean', torch.zeros(num_steps, num_features))
#         self.register_buffer('running_var', torch.ones(num_steps, num_features))
        
#     def forward(self, x, time_step):
#         # Handle all possible input shapes:
#         # 1) Non-SNN Conv: [batch, C, H, W]
#         # 2) Non-SNN Linear: [batch, features] 
#         # 3) SNN Conv: [seq_len=1, batch, C, H, W]
        
#         original_shape = x.shape
        
#         # Case 1: SNN input (5D)
#         if len(original_shape) == 5:
#             x = x[0]  # Take first time step -> [batch, C, H, W]
        
#         # Case 2: Linear layer (2D)
#         elif len(original_shape) == 2:
#             x = x.unsqueeze(-1).unsqueeze(-1)  # [batch, features, 1, 1]
        
#         # Now guaranteed 4D: [batch, C, H, W]
#         if len(x.shape) != 4:
#             raise ValueError(f"BNTT expected 4D input, got {x.shape}")
        
#         if self.training:
#             mean = x.mean([0, 2, 3], keepdim=True)  # Safer than dim=(0,2,3)
#             var = x.var([0, 2, 3], keepdim=True)
#             self.running_mean[time_step] = (1-self.alpha)*self.running_mean[time_step] + self.alpha*mean.squeeze()
#             self.running_var[time_step] = (1-self.alpha)*self.running_var[time_step] + self.alpha*var.squeeze()
#         else:
#             mean = self.running_mean[time_step].view(1, -1, 1, 1)
#             var = self.running_var[time_step].view(1, -1, 1, 1)
        
#         x_norm = (x - mean) / torch.sqrt(var + self.eps)
#         gamma = self.gamma[time_step].view(1, -1, 1, 1)
#         beta = self.beta[time_step].view(1, -1, 1, 1)
#         output = x_norm * gamma + beta
        
#         # Restore original shape if linear
#         if len(original_shape) == 2:
#             return output.squeeze(-1).squeeze(-1)
#         return output

# #SNN with BNTT model
# class SNN_LeNet5_BNTT(nn.Module):
#     def __init__(self, lifparameters, dataset_name="mnist", num_steps=30):
#         super(SNN_LeNet5_BNTT, self).__init__()
#         self.num_steps = num_steps
        
#         # Initialize LIF cells with spike counting
#         self.lif1 = LIFCellWithSpikeCount(lifparameters)
#         self.lif2 = LIFCellWithSpikeCount(lifparameters)
#         self.lif3 = LIFCellWithSpikeCount(lifparameters)
#         self.lif4 = LIFCellWithSpikeCount(lifparameters)

        
#         # First convolutional layer
#         if dataset_name == "cifar10":
#             self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5, stride=1)
#         elif dataset_name == "mnist" or dataset_name == "fashion":
#             self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1)
#         self.bntt1 = BNTT(6, num_steps)
#         self.lif1 = LIFCell(lifparameters)
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        
#         # Second convolutional layer
#         self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
#         self.bntt2 = BNTT(16, num_steps)
#         self.lif2 = LIFCell(lifparameters)
#         self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        
#         self.flat = nn.Flatten()
        
#         # Fully connected layers
#         if dataset_name == "cifar10":
#             self.lin1 = nn.Linear(16 * 5 * 5, 120)
#         elif dataset_name == "mnist" or dataset_name == "fashion":
#             self.lin1 = nn.Linear(16 * 4 * 4, 120)
#         self.bntt3 = BNTT(120, num_steps)
#         self.lif3 = LIFCell(lifparameters)
        
#         self.lin2 = nn.Linear(in_features=120, out_features=84)
#         self.bntt4 = BNTT(84, num_steps)
#         self.lif4 = LIFCell(lifparameters)
        
#         self.lin3 = LILinearCell(84, 10)

#     def forward(self, x):
#         # Input x shape: [seq_len=1, batch_size, channels, height, width]
#         seq_length, batch_size = x.shape[0], x.shape[1]
    
#         # Initialize states
#         s0 = s1 = s2 = s3 = so = None
#         voltages = torch.zeros(seq_length, batch_size, 10, device=x.device)

#         # Reset spike counts at start of forward pass <<< CHANGE 11052025 >>>
#         if self.training:
#             for name, module in self.named_modules():
#                 if isinstance(module, LIFCell) and hasattr(module, 'spike_count'):
#                     module.spike_count.zero_()


#         for ts in range(seq_length):
#             # Get current time step [batch_size, channels, height, width]
#             z = x[ts]
            
#             # First conv block
#             z = self.conv1(z)  # Now proper 4D input
#             z = self.bntt1(z, ts)
#             z, s0 = self.lif1(z, s0)
#             self.lif1.spike_count += z.sum()  # Count spikes <<< CHANGE 11052025 >>>
#             z = self.pool1(z)
            
#             # Second conv block
#             z = self.conv2(z)
#             z = self.bntt2(z, ts)
#             z, s1 = self.lif2(z, s1)
#             self.lif2.spike_count += z.sum()  # Count spikes <<< CHANGE 11052025 >>>
#             z = self.pool2(z)
            
#             # FC layers
#             z = self.flat(z)
#             z = self.lin1(z)

#             # For linear layers, we need to add dummy spatial dimensions
#             z = z.unsqueeze(-1).unsqueeze(-1) # [B, festures, 1, 1]
#             z = self.bntt3(z, ts)
#             z = z.squeeze(-1).squeeze(-1) #Back to [B, feature]

#             z, s2 = self.lif3(z, s2)
#             self.lif3.spike_count += z.sum()  # Count spikes <<< CHANGE 11052025 >>>
#             z = self.lin2(z)

#             z = z.unsqueeze(-1).unsqueeze(-1)
#             z = self.bntt4(z, ts)
#             z = z.squeeze(-1).squeeze(-1)

#             z, s3 = self.lif4(z, s3)
#             self.lif4.spike_count += z.sum()  # Count spikes <<< CHANGE 11052025 >>>
            
#             v, so = self.lin3(torch.nn.functional.relu(z), so)
#             voltages[ts] = v
            
#         return voltages



# class Model(nn.ModuleList):
#     def __init__(self, encoder, snn, decoder):
#         super(Model, self).__init__()
#         self.encoder = encoder
#         self.snn = snn
#         self.decoder = decoder

#     def forward(self, x):
#         x = self.encoder(x)
#         x = self.snn(x)
#         log_p_y = self.decoder(x)
#         return log_p_y



# def decode(x): #for spiking
#     x, _ = torch.max(x, 0)
#     log_p_y = torch.nn.functional.log_softmax(x, dim=1)
#     o = torch.argmax(log_p_y)
#     return log_p_y



# <<<<< --------------- ORIGINAL MODEL_SELECTION --------------- >>>>>>

# def model_selection(model_name = "lenet5", dataset_name = "mnist", snn_param = [200, 100, 0, 1, 0], T = 30): #snn standard norse parameters
#     if model_name == "lenet5":
#         return LeNet5(dataset_name=dataset_name)
#     elif model_name == "snnlenet5":
#         lifparameters = LIFParameters(  tau_syn_inv=torch.as_tensor(snn_param[0]), #inverse of tau syn
#                                         tau_mem_inv=torch.as_tensor(snn_param[1]), #inverse of tau mem
#                                         v_leak=torch.as_tensor(snn_param[2]), #leak voltage
#                                         v_th=torch.as_tensor(snn_param[3]), #threshold voltage
#                                         v_reset=torch.as_tensor(snn_param[4])) #reset voltage
#         return Model(encoder=ConstantCurrentLIFEncoder(T), snn=SNN_LeNet5(lifparameters, dataset_name), decoder=decode)
#     else:
#         print("Error: choose a correct model between: lenet5 - snnlenet5")

   

#    <<<<<<<<<<<<<<<<<<<<< UPDATED 22:17 PM 05/06/2025 >>>>>>>>>>>>>>>>>>>>>>>>

import torch
import torch.nn as nn
import torch.nn.functional as F




from norse.torch.module.lif import LIFCell, LIFParameters
from norse.torch import ConstantCurrentLIFEncoder

# --- PolyReLU: Degree-2 or Degree-3 polynomial approximation ---
class PolyReLU(nn.Module):
    def __init__(self, a=0.125, b=0.5):
        super().__init__()
        self.a = a
        self.b = b
    def forward(self, x):
        return self.a * x * x + self.b * x

# --- Standard LIFCell with spike count tracking ---
class LIFCellWithSpikeCount(LIFCell):
    def __init__(self, p):
        super().__init__(p)
        self.spike_count = 0

    def forward(self, x, s=None):
        out, new_state = super().forward(x, s)
        self.spike_count += (out > 0).sum().item()
        return out, new_state

    def reset_spikes(self):
        self.spike_count = 0

# --- PolyLIFCell: Polynomial activation in LIF ---
class PolyLIFCell(LIFCell):
    def __init__(self, p, degree=2):
        super().__init__(p)
        self.degree = degree
        self.spike_count = 0

    def forward(self, x, s=None):
        # ENFORCE float dtype here
        #print(f"[PolyLIFCell] x.dtype: {x.dtype}, min: {x.min().item()}, max: {x.max().item()}")
        assert x.dtype in (torch.float32, torch.float64), f"Input to PolyLIFCell is {x.dtype}, expected float32/64"
        
        if self.degree == 2: 
            poly_x = -0.10 * x**2 + 0.5 * x + 0.15 # This is call Quadratic PolyLIF or 0.5 2.0 1.0 / 0.5 0.7 0.1
            #poly_x = 2.0 * (x - 0.5) # This is Degree=1 polynomial
        elif self.degree == 3:
            poly_x = 0.05 * x**3 + 0.3 * x**2 + 0.6 * x
        else:
            poly_x = x
        out, new_state = super().forward(poly_x, s)
        self.spike_count += (out > 0).sum().item()
        return out, new_state

# --- BNTT block for SNN ---
class BNTT(nn.Module):
    def __init__(self, num_features, num_steps, alpha=0.1, eps=1e-4):
        super().__init__()
        self.num_steps = num_steps
        self.gamma = nn.Parameter(torch.ones(num_steps, num_features))
        self.beta = nn.Parameter(torch.zeros(num_steps, num_features))
        self.register_buffer('running_mean', torch.zeros(num_steps, num_features))
        self.register_buffer('running_var', torch.ones(num_steps, num_features))
        self.alpha = alpha
        self.eps = eps
    def forward(self, x, t):
        shape = x.shape
        if len(shape) == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        mean = x.mean([0,2,3], keepdim=True)
        var = x.var([0,2,3], keepdim=True)
        if self.training:
            self.running_mean[t] = (1-self.alpha)*self.running_mean[t] + self.alpha*mean.squeeze()
            self.running_var[t] = (1-self.alpha)*self.running_var[t] + self.alpha*var.squeeze()
        else:
            mean = self.running_mean[t].view(1, -1, 1, 1)
            var = self.running_var[t].view(1, -1, 1, 1)
        x_norm = (x-mean) / torch.sqrt(var + self.eps)
        gamma = self.gamma[t].view(1,-1,1,1)
        beta = self.beta[t].view(1,-1,1,1)
        out = x_norm * gamma + beta
        if len(shape)==2:
            out = out.squeeze(-1).squeeze(-1)
        return out

# --- LeNet5 with PolyReLU ---
class LeNet5(nn.Module):
    def __init__(self, dataset_name="mnist", activation="relu"):
        super().__init__()
        act_cls = nn.ReLU if activation == "relu" else PolyReLU
        in_channels = 3 if dataset_name == "cifar10" else 1
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5, stride=1)
        self.act1 = act_cls()
        self.pool1 = nn.AvgPool2d(2,2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        self.act2 = act_cls()
        self.pool2 = nn.AvgPool2d(2,2)
        self.flat = nn.Flatten()
        flat_dim = 16*5*5 if dataset_name == "cifar10" else 16*4*4
        self.lin1 = nn.Linear(flat_dim, 120)
        self.act3 = act_cls()
        self.lin2 = nn.Linear(120, 84)
        self.act4 = act_cls()
        self.lin3 = nn.Linear(84, 10)
    def forward(self, x):
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        x = self.flat(x)
        x = self.act3(self.lin1(x))
        x = self.act4(self.lin2(x))
        x = self.lin3(x)
        return x

# --- SNN PolyLIF (Vanilla) ---
class SNN_LeNet5(nn.Module):
    def __init__(self, lifparameters, dataset_name="mnist", poly=True):
        super().__init__()
        in_channels = 3 if dataset_name == "cifar10" else 1
        cell = PolyLIFCell if poly else LIFCellWithSpikeCount
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5)
        self.lif1 = cell(lifparameters)
        self.pool1 = nn.AvgPool2d(2,2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.lif2 = cell(lifparameters)
        self.pool2 = nn.AvgPool2d(2,2)
        self.flat = nn.Flatten()
        flat_dim = 16*5*5 if dataset_name == "cifar10" else 16*4*4
        self.lin1 = nn.Linear(flat_dim, 120)
        self.lif3 = cell(lifparameters)
        self.lin2 = nn.Linear(120, 84)
        self.lif4 = cell(lifparameters)
        self.lin3 = nn.Linear(84, 10)
    def forward(self, x):
        #print(f"[SNN_LeNet5] x dtype at entry: {x.dtype}, shape: {x.shape}")
        x = x.float()  # <--- force to float32!
        seq_length = x.shape[0]
        batch_size = x.shape[1]
        s0 = s1 = s2 = s3 = so = None
        voltages = torch.zeros(seq_length, batch_size, 10, device=x.device)
        for ts in range(seq_length):
            z = self.conv1(x[ts])
            z, s0 = self.lif1(z, s0)
            z = self.pool1(z)
            z = self.conv2(z)
            z, s1 = self.lif2(z, s1)
            z = self.pool2(z)
            z = self.flat(z)
            z = self.lin1(z)
            z, s2 = self.lif3(z, s2)
            z = self.lin2(z)
            z, s3 = self.lif4(z, s3)
            v = self.lin3(z)
            voltages[ts] = v
        return voltages
    def reset_spikes(self):
        for layer in [self.lif1, self.lif2, self.lif3, self.lif4]:
            if hasattr(layer, 'reset_spikes'):
                layer.reset_spikes()

# --- SNN PolyLIF+BNTT ---
class SNN_LeNet5_BNTT(nn.Module):
    def __init__(self, lifparameters, dataset_name="mnist", num_steps=30, poly=True):
        super().__init__()
        in_channels = 3 if dataset_name == "cifar10" else 1
        cell = PolyLIFCell if poly else LIFCellWithSpikeCount
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5)
        self.bntt1 = BNTT(6, num_steps)
        self.lif1 = cell(lifparameters)
        self.pool1 = nn.AvgPool2d(2,2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.bntt2 = BNTT(16, num_steps)
        self.lif2 = cell(lifparameters)
        self.pool2 = nn.AvgPool2d(2,2)
        self.flat = nn.Flatten()
        flat_dim = 16*5*5 if dataset_name == "cifar10" else 16*4*4
        self.lin1 = nn.Linear(flat_dim, 120)
        self.bntt3 = BNTT(120, num_steps)
        self.lif3 = cell(lifparameters)
        self.lin2 = nn.Linear(120, 84)
        self.bntt4 = BNTT(84, num_steps)
        self.lif4 = cell(lifparameters)
        self.lin3 = nn.Linear(84, 10)
        self.num_steps = num_steps
    def forward(self, x):
        x = x.float()  # <--- force to float32!
        seq_length, batch_size = x.shape[0], x.shape[1]
        s0 = s1 = s2 = s3 = None
        voltages = torch.zeros(seq_length, batch_size, 10, device=x.device)
        for ts in range(seq_length):
            z = self.conv1(x[ts])
            z = self.bntt1(z, ts)
            z, s0 = self.lif1(z, s0)
            z = self.pool1(z)
            z = self.conv2(z)
            z = self.bntt2(z, ts)
            z, s1 = self.lif2(z, s1)
            z = self.pool2(z)
            z = self.flat(z)
            z = self.lin1(z)
            z = self.bntt3(z, ts)
            z, s2 = self.lif3(z, s2)
            z = self.lin2(z)
            z = self.bntt4(z, ts)
            z, s3 = self.lif4(z, s3)
            v = self.lin3(z)
            voltages[ts] = v
        return voltages
    def reset_spikes(self):
        for layer in [self.lif1, self.lif2, self.lif3, self.lif4]:
            if hasattr(layer, 'reset_spikes'):
                layer.reset_spikes()

# --- Model selection utility ---
def model_selection(model_name="lenet5", dataset_name="mnist", snn_param=[200.0, 100.0, 0.0, 0.5, 0.0], T=30, activation="relu", use_poly=True):
    lifparameters = LIFParameters(
        tau_syn_inv=torch.tensor(snn_param[0], dtype=torch.float32),
        tau_mem_inv=torch.tensor(snn_param[1], dtype=torch.float32),
        v_leak=torch.tensor(snn_param[2], dtype=torch.float32),
        v_th=torch.tensor(snn_param[3], dtype=torch.float32),
        v_reset=torch.tensor(snn_param[4], dtype=torch.float32)
    )
    if model_name == "lenet5":
        return LeNet5(dataset_name=dataset_name, activation=activation if not use_poly else "polyrelu")
    elif model_name == "snnlenet5":
        return SNN_LeNet5(lifparameters, dataset_name, poly=use_poly)
    elif model_name == "snnlenet5bntt":
        return SNN_LeNet5_BNTT(lifparameters, dataset_name, num_steps=T, poly=use_poly)
    else:
        raise ValueError("Unknown model_name!")