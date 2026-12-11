from typing import Any, List
import torch
import numpy as np


device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

class DiffusionModel:
    def __init__(self, model, schedule):
        self.model = model
        self.schedule = schedule
    
    def forward_step(self, z, t, source, replace_attn=None):
        alpha, alpha_prev = self.schedule(t), self.schedule(t-1)
        z_prev = np.sqrt(alpha_prev) / np.sqrt(alpha) * z + np.sqrt(alpha_prev) * (np.sqrt(1 / alpha_prev - 1) - np.sqrt(1 / alpha - 1)) * self.model.predict(z, t, source, replace_attn=replace_attn)
        return z_prev, self.model.attn_map
    
    def edit_step(self, z_source, z_target, t, source, target):
        z_source_prev, attention_map = self.forward_step(z_source, t, source)
        z_target_prev, _ = self.forward_step(z_target, t, target, replace_attn = attention_map) 
        return z_source_prev, z_target_prev
    
    def backward_step(self, z_prev, t_prev, source):
        alpha, alpha_prev = self.schedule(t_prev + 1), self.schedule(t_prev)
        z = np.sqrt(alpha) / np.sqrt(alpha_prev) * z_prev + np.sqrt(alpha) * (np.sqrt(1 / alpha - 1) - np.sqrt(1 / alpha_prev - 1)) * self.model.predict(z_prev, t_prev, source)
        return z

class DiffusionProcess:
    def __init__(self, model: DiffusionModel, T, device) -> None:
        self.model = model
        self.T = T
        self.device = device
    
    def invert(self, z_0, source):
        z_inverse = [z_0]
        for t in range(1, self.T+1):
            z_inverse.append(
                self.model.backward_step(z_inverse[-1], t-1, source) # this step involves reversing the ODE specified by DDIM with sigma=0
            )
        return z_inverse
    
    def ddim(self, z_T, source, target):
        z_source = [None] * (self.T + 1)
        z_target = [None] * (self.T + 1)
        z_source[self.T] = z_target[self.T] = z_T
        
        for t in range(self.T, 0, -1):
            z_source[t-1], z_target[t-1] = self.model.edit_step(z_source[t], z_target[t], t, source, target)

        return z_source, z_target

    def direct_inversion(self, z_T, z_inverse, source, target):
        z_source = [None] * (self.T + 1)
        z_target = [None] * (self.T + 1)
        z_source[self.T] = z_target[self.T] = z_T
        
        for t in range(self.T, 0, -1):
            z_source[t-1], _ = self.model.forward_step(z_source[t], t, source)
            diff = z_inverse[t-1] - z_source[t-1]
            
            z_source[t-1], z_target[t-1] = self.model.edit_step(z_source[t], z_target[t], t, source, target)
            z_source[t-1] += diff
    
        return z_source, z_target
    
def print_evals(evals, z_0, mask, target):
    from PnPInversion.evaluation.matrics_calculator import MetricsCalculator

    ddim = evals["ddim"]["target"][0]
    direct_inversion = evals["direct_inversion"]["target"][0]
    metrics = MetricsCalculator(device)
    
    # SSIM: 
    ssim_ddim = metrics.calculate_ssim(ddim, z_0, mask, mask)
    ssim_direct_inversion = metrics.calculate_ssim(direct_inversion, z_0, mask, mask)
    
    # LPIPS
    lpips_ddim = metrics.calculate_lpips(ddim, z_0, mask, mask)
    lpips_di = metrics.calculate_lpips(direct_inversion, z_0, mask, mask)
    
    # CLIP 
    clip_ddim = metrics.calculate_clip_similarity(ddim, target)
    clip_di = metrics.calculate_clip_similarity(direct_inversion, target)
    
    print(
        f"""
        SSIM: 
            DDIM: {ssim_ddim}, 
            Direct Inversion: {ssim_direct_inversion},
        LPIPS    
            DDIM: {lpips_ddim},
            Direct Inversion: {lpips_di},
        CLIP
            DDIM: {clip_ddim},
            Direct Inversion: {clip_di},
        """
    )
        
        
if __name__ == "__main__":
    model = DiffusionModel("StableDiffusion_V1.4", schedule="Linear")
    T = 1000
    diffusion = DiffusionProcess(model, T, device)
    z_0, source, target, mask = get_image
    
    z_inverse: List = diffusion.invert(z_0, source)
    z_T = z_inverse[-1]
    
    evals = {}
    
    ## Regular DDIM
    z_source, z_target = diffusion.ddim(z_T, source, target) # fills in z_target by using z_source's attention maps
    evals["ddim"] = {"source": z_source, "target": z_target}
    
    ## Direct Inversion
    z_source, z_target = diffusion.direct_inversion(z_inverse, z_target, source, target) # fills in z_target using s_inverse's attention maps
    evals["direct_inversion"] = {"source": z_source, "target": z_target}
    
    # Evaluation
    print_evals(evals, z_0, mask, target)
