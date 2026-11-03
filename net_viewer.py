
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
from scene import Scene
from scene.cameras import Camera
import cv2, sys
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from utils.system_utils import searchForMaxIteration
from gaussian_renderer import render

from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import math
import struct
import time
import gaussian_renderer.network as net
import numpy as np


def render_network(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, graft_M = 1, graft_K = 1, graft_C = 16):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, graft_modes=graft_M,
                                  graft_spaces=graft_K, graft_feat_dim=graft_C)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        # auto-detect a graft checkpoint and rebuild the operator stack
        import glob
        graft_mixer = None
        graft_bundle = None
        graft_ckpts = glob.glob(os.path.join(dataset.model_path, "graft_*.pth"))
        if len(graft_ckpts) > 0:
            graft_path = max(graft_ckpts, key=lambda p: int(p.split('_')[-1].split('.')[0]))
            graft_state = torch.load(graft_path)
            from graft_net import GraftAppearanceMixer, GraftFullStack
            if graft_state.get('graft_mode') == 'full':
                graft_stack = GraftFullStack(content_dim=10, embed_dim=8,
                                             n_spaces=graft_state['graft_K'],
                                             n_modes=graft_state['graft_M'],
                                             feat_dim=graft_state['graft_C'],
                                             rank=graft_state['graft_rank'],
                                             rho=graft_state['graft_rho']).cuda()
                graft_stack.load_state_dict(graft_state['graft_stack'])
                graft_bundle = {'mode': 'full', 'stack': graft_stack}
            else:
                graft_mixer = GraftAppearanceMixer(content_dim=10, embed_dim=8,
                                                   n_modes=graft_state['graft_M'],
                                                   rho=graft_state['graft_rho']).cuda()
                graft_mixer.load_state_dict(graft_state['graft_mixer'])

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        pts = gaussians.get_xyz.cpu().numpy()
        
        center = np.mean(pts, axis=0)
        min_pos = np.min(pts, axis=0)
        max_pos = np.max(pts, axis=0)
        radius = np.linalg.norm(max_pos - min_pos)

        test_views = scene.getTestCameras()
        HWK = test_views[0].HWK
        fovX, fovY = test_views[0].FoVx, test_views[0].FoVy
        
        while net.conn is None:
          print('wait for client...')
          net.try_connect()
          time.sleep(1)
          
        info = struct.pack('ii', HWK[1],HWK[0])
        net.send(info)
        info = struct.pack('ffff', *center, radius)
        net.send(info)

        while net.conn is not None:
            try:
                pst_mode = struct.unpack('i', net.read())[0]
                campose = np.frombuffer(net.read(), dtype=np.float32).reshape(4,4)
                campose = np.linalg.inv(campose)

                R = campose[:3,:3]
                T = campose[:3,3:].squeeze(-1)
                view = Camera(0, R, T, fovX, fovY, None, None, None, 0, HWK = HWK)
                res = render(view, gaussians, pipeline, background, graft_mixer=graft_mixer, graft_bundle=graft_bundle)
                if pst_mode == 0:
                    image = res["render"]
                elif pst_mode == 1:
                    image = res["refl_strength_map"].expand(3,-1,-1)
                elif pst_mode == 2:
                    image = res["base_color_map"]
                elif pst_mode == 3:  
                    image = res["refl_color_map"]
                elif pst_mode == 4:  
                    image = res["normal_map"]*0.5+0.5
                net.send(torch.clamp(image, min=0, max=1.0).permute(1, 2, 0).flatten().contiguous().cpu().numpy().astype('float32').tobytes())
            except :
                break
            

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    # set to the grafted mode count (e.g. 3) when viewing a grafted model;
    # --graft_K/--graft_C are only needed when no graft_*.pth checkpoint exists
    parser.add_argument("--graft_M", default=1, type=int)
    parser.add_argument("--graft_K", default=1, type=int)
    parser.add_argument("--graft_C", default=16, type=int)
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    net.init('127.0.0.1', 12357)
    render_network(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test,
                   graft_M=args.graft_M, graft_K=args.graft_K, graft_C=args.graft_C)

    