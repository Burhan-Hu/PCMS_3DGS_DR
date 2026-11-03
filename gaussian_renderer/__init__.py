#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math, time
import torch.nn.functional as F
import diff_gaussian_rasterization_c3
import diff_gaussian_rasterization_c7 
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.general_utils import sample_camera_rays, get_env_rayd1, get_env_rayd2
import numpy as np

# rayd: x,3, from camera to world points
# normal: x,3
# all normalized
def reflection(rayd, normal):
    refl = rayd - 2*normal*torch.sum(rayd*normal, dim=-1, keepdim=True)
    return refl

def sample_cubemap_color(rays_d, env_map):
    H,W = rays_d.shape[:2]
    outcolor = torch.sigmoid(env_map(rays_d.reshape(-1,3)))
    # when the envmap carries M modes (3M channels), only the first RGB triplet
    # is used for visualization
    outcolor = outcolor.reshape(H,W,-1)[..., :3].permute(2,0,1)
    return outcolor

def get_refl_color_modes(envmap, HWK, R, T, normal_map, base_color, refl_strength, graft_mixer):
    """Grafted mode mixture over the deferred-reflection queries.

    The single environment-map query of the host method is widened into a
    camera-agnostic basis of M queries (one RGB triplet per mode on the cubemap),
    and the per-pixel mixing coefficients are generated from the camera pose by
    the grafted operator (content prior + camera preference + low-rank
    camera-content interaction, all in logit space)."""
    rays_d = sample_camera_rays(HWK, R, T)
    rays_d = reflection(rays_d, normal_map)
    H, W = rays_d.shape[:2]
    env_out = envmap(rays_d.reshape(-1, 3))                            # N x 3M
    modes = torch.sigmoid(env_out).reshape(H, W, -1, 3).permute(2, 3, 0, 1)  # M,3,H,W
    content = torch.cat([
        base_color.permute(1, 2, 0),    # H,W,3  diffuse base color
        refl_strength.permute(1, 2, 0), # H,W,1  reflection strength
        normal_map,                     # H,W,3  surface normal
        rays_d,                         # H,W,3  reflected direction
    ], dim=-1)                          # H,W,10 per-pixel shading statistics
    pi = graft_mixer(content, R, T)     # H,W,M mixing weights
    refl_color = torch.einsum('mchw,hwm->chw', modes, pi)
    return refl_color, pi

def get_refl_color(envmap: torch.Tensor, HWK, R, T, normal_map): #RT W2C
    rays_d = sample_camera_rays(HWK, R, T)
    rays_d = reflection(rays_d, normal_map)
    #rays_d = rays_d.clamp(-1, 1) # avoid numerical error when arccos
    return sample_cubemap_color(rays_d, envmap)

def render_env_map(pc: GaussianModel):
    env_cood1 = sample_cubemap_color(get_env_rayd1(512,1024), pc.get_envmap)
    env_cood2 = sample_cubemap_color(get_env_rayd2(512,1024), pc.get_envmap)
    return {'env_cood1': env_cood1, 'env_cood2': env_cood2}

def render_full_spaces(viewpoint_camera, pc, rasterizer_c7, bg_map, means3D, means2D, scales, rotations, graft_bundle):
    """Full graft: K subspace rasterization passes + per-space mode mixtures
    + hypernetwork-modulated subspace fusion. Returns the fused image and the
    intermediate maps. Geometry (xyz/scale/rotation) is shared; subspaces
    differ in opacity, reflection strength, SH-DC appearance and envmap."""
    stack = graft_bundle['stack']
    K = pc.graft_spaces
    M = pc.graft_modes
    C = pc.graft_feat_dim
    R, T = viewpoint_camera.R, viewpoint_camera.T
    HWK = viewpoint_camera.HWK
    campos = viewpoint_camera.camera_center

    normals = pc.get_min_axis(campos)                       # N,3

    base_maps, s_maps, contents = [], [], []
    normal_map, rays_d = None, None
    radii_union = None
    for k in range(K):
        shs_k = pc.get_space_shs(k)                         # N,coeffs,3
        op_k = pc.get_space_opacity(k)                      # N,1
        refl_k = pc.get_space_refl(k)                       # N,1
        input_ts = torch.cat([torch.zeros_like(normals), normals, refl_k], dim=-1)
        out_k, r_k = rasterizer_c7(
            means3D = means3D, means2D = means2D, shs = shs_k,
            colors_precomp = input_ts, opacities = op_k,
            scales = scales, rotations = rotations, cov3D_precomp = None,
            bg_map = bg_map)
        radii_union = r_k if radii_union is None else torch.maximum(radii_union, r_k)
        base_k = out_k[:3]                                  # 3,H,W
        s_k = out_k[6:7]                                    # 1,H,W
        normal_map = out_k[3:6].permute(1, 2, 0)
        normal_map = normal_map / (torch.norm(normal_map, dim=-1, keepdim=True) + 1e-6)
        rays_d = reflection(sample_camera_rays(HWK, R, T), normal_map)   # H,W,3
        content_k = torch.cat([
            base_k.permute(1, 2, 0), s_k.permute(1, 2, 0),
            normal_map, rays_d], dim=-1)                    # H,W,10
        base_maps.append(base_k)
        s_maps.append(s_k)
        contents.append(content_k)

    base_stack = torch.stack(base_maps)                     # K,3,H,W
    s_stack = torch.stack(s_maps)                           # K,1,H,W
    content_all = torch.stack(contents, dim=2)              # H,W,K,10

    pi = stack.mode_weights(content_all, R, T)              # H,W,K,M
    refl_maps = []
    H, W = rays_d.shape[:2]
    for k in range(K):
        feats = pc.env_maps[k](rays_d.reshape(-1, 3))       # Npix, M*C
        feats = feats.reshape(H, W, M, C)
        refl_k_map = stack.decode_modes(feats, pi[:, :, k, :], k)        # H,W,3
        refl_maps.append(refl_k_map.permute(2, 0, 1))                    # 3,H,W
    refl_stack = torch.stack(refl_maps)                     # K,3,H,W

    I_stack = (1 - s_stack) * base_stack + s_stack * refl_stack        # K,3,H,W

    omega = stack.fuse(contents[0], R, T)                   # gate sees space-0 statistics
    final_image = torch.einsum('kchw,hwk->chw', I_stack, omega).contiguous()
    return final_image, normal_map, omega, pi, base_stack, s_stack, refl_stack, radii_union

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, initial_stage = False, more_debug_infos = False, graft_mixer = None, graft_bundle = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    imH = int(viewpoint_camera.image_height)
    imW = int(viewpoint_camera.image_width)

    def get_setting(Setting):
        raster_settings = Setting(
            image_height=imH,
            image_width=imW,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=pipe.debug
        )
        return raster_settings
    
    # init rasterizer with various channels
    Setting_c3 = diff_gaussian_rasterization_c3.GaussianRasterizationSettings
    Setting_c7 = diff_gaussian_rasterization_c7.GaussianRasterizationSettings
    rasterizer_c3 = diff_gaussian_rasterization_c3.GaussianRasterizer(get_setting(Setting_c3))
    rasterizer_c7 = diff_gaussian_rasterization_c7.GaussianRasterizer(get_setting(Setting_c7))

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacities = pc.get_opacity
    scales = pc.get_scaling
    rotations = pc.get_rotation
    shs = pc.get_features
    
    bg_map_const = bg_color[:,None,None].cuda().expand(3, imH, imW)
    #bg_map_zero = torch.zeros_like(bg_map_const)

    if initial_stage:
        base_color, _radii = rasterizer_c3(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = None,
            opacities = opacities,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = None,
            bg_map = bg_map_const)

        return {
            "render": base_color,
            "viewspace_points": screenspace_points,
            "visibility_filter" : _radii > 0,
            "radii": _radii}

    normals = pc.get_min_axis(viewpoint_camera.camera_center) # x,3

    bg_map = torch.cat([bg_map_const, torch.zeros(4,imH,imW, device='cuda')], dim=0)
    if graft_bundle is not None and graft_bundle.get('mode') == 'full':
        final_image, normal_map, omega, pi, base_stack, s_stack, refl_stack, _radii = render_full_spaces(
            viewpoint_camera, pc, rasterizer_c7, bg_map,
            means3D, means2D, scales, rotations, graft_bundle)
        results = {
            "render": final_image,
            "space_weights": omega,              # H,W,K subspace fusion weights
            "refl_mixing_weights": pi,           # H,W,K,M per-space mode weights
            "base_color_map": base_stack[0],
            "space_base_maps": base_stack,
            "space_refl_strength": s_stack,
            "space_refl_colors": refl_stack,
            "normal_map": normal_map.permute(2, 0, 1),   # C,H,W like the vanilla branch
            "viewspace_points": screenspace_points,
            "visibility_filter" : _radii > 0,
            "radii": _radii}
        return results

    refl_ratio = pc.get_refl

    input_ts = torch.cat([torch.zeros_like(normals), normals, refl_ratio], dim=-1)
    bg_map = torch.cat([bg_map_const, torch.zeros(4,imH,imW, device='cuda')], dim=0)
    out_ts, _radii = rasterizer_c7(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = input_ts,
        opacities = opacities,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = None,
        bg_map = bg_map)
    
    base_color = out_ts[:3,...] # 3,H,W
    refl_strength = out_ts[6:7,...] #
    normal_map = out_ts[3:6,...] 

    normal_map = normal_map.permute(1,2,0)
    normal_map = normal_map / (torch.norm(normal_map, dim=-1, keepdim=True)+1e-6)

    refl_pi = None
    if graft_mixer is not None:
        refl_color, refl_pi = get_refl_color_modes(
            pc.get_envmap, viewpoint_camera.HWK, viewpoint_camera.R, viewpoint_camera.T,
            normal_map, base_color, refl_strength, graft_mixer)
    else:
        refl_color = get_refl_color(pc.get_envmap, viewpoint_camera.HWK, viewpoint_camera.R, viewpoint_camera.T, normal_map)

    final_image = (1-refl_strength) * base_color + refl_strength * refl_color

    results = {
        "render": final_image,
        "refl_strength_map": refl_strength,
        'normal_map': normal_map.permute(2,0,1),
        "refl_color_map": refl_color,
        "base_color_map": base_color,
        "viewspace_points": screenspace_points,
        "visibility_filter" : _radii > 0,
        "radii": _radii
    }
    if refl_pi is not None:
        results["refl_mixing_weights"] = refl_pi

    return results
