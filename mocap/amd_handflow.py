"""AMD inference-only imports and bounded checkpoint loading for HandFlow."""
import importlib
import sys
import types


def crop_dataset():
    # HaMeR's datasets/__init__ imports training-only WebDataset loaders.
    # Load the unchanged inference crop and relative utils under a private
    # package name, without replacing HaMeR's own package or its transforms.
    from .paths import UPSTREAM
    name='_rgbmocap_hamer_inference'
    if name not in sys.modules:
        package=types.ModuleType(name)
        package.__path__=[str(UPSTREAM/'HaMeR/hamer/datasets')]
        sys.modules[name]=package
    return importlib.import_module(name+'.vitdet_dataset').ViTDetDataset


def checkpoint(path):
    import torch
    return torch.load(path,map_location='cpu',weights_only=False,mmap=True)


def load_hamer(factory, path, device='cuda'):
    # Keep constructor constants/buffers on CPU (ViT reads its drop-path
    # schedule), but don't allocate the 2.5 GB random parameter copy.
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=False):
        model=factory()
    state=checkpoint(path)['state_dict'];expected=model.state_dict()
    if set(state)!=set(expected):
        raise RuntimeError('Missing key or unexpected key in HaMeR checkpoint.')
    for key,value in state.items():
        if value.shape!=expected[key].shape:
            raise RuntimeError('HaMeR checkpoint shape differs for '+key)
    keys=list(state);del state,value,expected
    # Windows can retain all resident pages while any tensor references the
    # mapping. Reopen bounded groups so each mapping closes after its transfer.
    # This avoids a multi-GB host working-set spike on a 16 GB machine.
    loaded={}
    for first in range(0,len(keys),16):
        state=checkpoint(path)['state_dict']
        for key in keys[first:first+16]:
            loaded[key]=state[key].to(device=device,copy=True)
        del state
    model.load_state_dict(loaded,strict=True,assign=True)
    if any(t.is_meta for t in (*model.parameters(),*model.buffers())):
        raise RuntimeError('HaMeR checkpoint left uninitialized tensors.')
    del loaded
    return model.eval().to(device)


def precision():
    import torch
    from .amd_attention import supported
    return 'fp16' if supported(torch) else 'fp32'


def feature_precision(model):
    """Measured RX 7600 policy; hand head and temporal inference remain FP32."""
    import torch
    if precision()=='fp32':
        return 'fp32'
    model.backbone.half()
    original=model.backbone.forward
    def forward(images):
        return original(images.to(dtype=torch.float16)).float()
    model.backbone.forward=forward
    return 'fp16'


def mano_directory():
    # Reuse the registered-array conversion already used by ExMR. The legacy
    # source pickle remains untouched; no Chumpy training runtime is needed.
    from .paths import UPSTREAM,HOME
    from .exmr_backend import prepare_mano
    weights=HOME/'cache/handflow'
    prepare_mano(UPSTREAM/'ExMR',weights)
    return weights/'hamer/data/mano'
