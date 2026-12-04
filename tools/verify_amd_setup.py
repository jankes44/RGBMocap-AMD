"""Model-free verification; successful setup is distinct from downloaded weights."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def verify():
    os.environ.update(RGB_MOCAP_BACKEND='rocm', RGB_MOCAP_DATA=str(ROOT),
        HF_HOME=str(ROOT/'cache/huggingface'), TORCH_HOME=str(ROOT/'cache/torch'),
        YOLO_CONFIG_DIR=str(ROOT/'cache/ultralytics'))
    from mocap.amd_runtime import verify as verify_runtime
    from tools.setup_amd import gvhmr_asset_specs
    from tools.pinned_download import valid
    for spec in gvhmr_asset_specs():
        if not valid(ROOT/spec['path'], spec):
            raise RuntimeError('Missing or invalid GVHMR support data: ' + spec['path'])
    result = verify_runtime(ROOT)
    import torch
    import torchvision
    from mocap.amd_attention import configure_worker, attention
    configure_worker()
    result['architecture'] = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    torch.manual_seed(42)
    torch.set_num_threads(4)
    for dtype in (torch.float32, torch.float16):
        a, b = torch.randn(64, 64), torch.randn(64, 64)
        actual = (a.to('cuda', dtype) @ b.to('cuda', dtype)).float().cpu()
        torch.testing.assert_close(actual, a @ b, rtol=.03, atol=.03)
        conv = torch.nn.Conv2d(3, 4, 3).eval()
        x = torch.randn(1, 3, 16, 16)
        with torch.no_grad():
            expected = conv(x)
            actual = conv.to('cuda', dtype)(x.to('cuda', dtype)).float().cpu()
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.005)
        q = torch.randn(1, 4, 32, 32, device='cuda', dtype=dtype)
        if not torch.isfinite(torch.nn.functional.scaled_dot_product_attention(q, q, q)).all():
            raise RuntimeError('GPU attention produced non-finite output')
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.], [20., 20., 30., 30.]], device='cuda')
    keep = torchvision.ops.nms(boxes, torch.tensor([.9, .8, .7], device='cuda'), .5)
    if keep.cpu().tolist() != [0, 2]:
        raise RuntimeError('GPU torchvision NMS failed')
    torch.cuda.synchronize()
    result['feature_fast_attention'] = bool(getattr(torch, '_rgbmocap_fast_attention', False))
    if result['feature_fast_attention']:
        q = torch.randn(1, 20, 1029, 64, device='cuda', dtype=torch.bfloat16)
        with attention(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            if not torch.isfinite(torch.nn.functional.scaled_dot_product_attention(q, q, q)).all():
                raise RuntimeError('SAM fast attention verification failed')
        torch.cuda.synchronize()
        operators = [event.key for event in profile.key_averages() if 'scaled_dot_product' in event.key]
        if not any('flash_attention' in name or 'efficient_attention' in name for name in operators):
            raise RuntimeError('The tested AMD fast-attention kernel did not execute')
        result['attention_operators'] = operators
    from mocap.correction import backend
    backend()
    from mocap.video import executable
    for name in ('ffmpeg', 'ffprobe'):
        subprocess.run([executable(name), '-version'], check=True, stdout=subprocess.DEVNULL)
    from mocap.exmr_backend import activate
    (ROOT/'cache/exmr/assets/hamer/hamer_ckpts').mkdir(parents=True, exist_ok=True)
    activate()
    for name in ('PySide6.QtWidgets', 'mocap.gui', 'mocap.fbx_export',
                 'exmr.model.exmr', 'exmr.preprocessing.keypoints.sapiens2',
                 'exmr.preprocessing.body_features', 'exmr.preprocessing.hand_features'):
        importlib.import_module(name)
    # Separate imports avoid collisions between the model-specific source trees.
    subprocess.run([sys.executable, '-X', 'utf8', '-c',
        "from mocap.engines import activate; activate('GVHMR'); "
        "from hmr4d.utils.preproc.vitpose import VitPoseExtractor; "
        "from hmr4d.utils.preproc.vitfeat_extractor import Extractor; "
        "from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, '-X', 'utf8', '-c',
        "from mocap.engines import activate; activate('HandFlow'); "
        "from mocap.amd_handflow import crop_dataset; crop_dataset(); "
        "import model.flow_matching.denoiser; import utils.inference_utils"], cwd=ROOT, check=True)
    result.update(passed=True, tests=['fp32/fp16 matmul', 'convolution', 'attention',
        'GPU NMS', 'native correction import', 'FFmpeg/ffprobe', 'GUI/ExMR/GVHMR/HandFlow imports'],
        python=sys.version.split()[0], torchvision=str(torchvision.__version__),
        model_inference_tested=False)
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.unlink(missing_ok=True)
    result = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)
