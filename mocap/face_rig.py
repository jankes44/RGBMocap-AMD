"""Local SMPL-X facial controls, fitted independently of body/finger motion.

Derived shapes remain subject to the user's registered body-model terms.
No model geometry is bundled with this module.
"""
import numpy as np
from scipy.spatial.transform import Rotation

NAMES = ['jawOpen', 'eyeBlinkLeft', 'eyeBlinkRight'] + [f'Expression_{i+1:03}' for i in range(100)]


def build(model_path):
    with np.load(model_path, allow_pickle=False) as data:
        neutral = data['v_template'].astype(np.float64)
        skin = data['weights'].astype(np.float64)
        directions = data['shapedirs'][:, :, 300:400].transpose(2, 0, 1).copy()
        if directions.shape != (100, len(neutral), 3):
            raise ValueError('The facial rig requires the full SMPL-X expression basis.')
        jaw_center = data['J_regressor'][22] @ neutral
        rotation = Rotation.from_rotvec([.5, 0, 0]).as_matrix()
        pose = data['posedirs'][:, :, 21*9:22*9] @ (rotation-np.eye(3)).reshape(9)
        posed = neutral+pose
        jaw = pose + skin[:, 22, None]*((posed-jaw_center)@rotation.T+jaw_center-posed)
        landmarks = np.einsum('pvc,pv->pc', neutral[data['f'][data['lmk_faces_idx']]], data['lmk_bary_coords'])
    mask = np.clip((skin[:, [15, 22, 23, 24]].sum(1)-.05)/.7, 0, 1)
    directions *= mask[None, :, None]
    jaw *= mask[:, None]
    blinks = []
    for corners in [(42, 45), (36, 39)]:
        points = landmarks[np.array(corners)-17]
        center = points.mean(0)
        sx = (neutral[:, 0]-center[0])/(abs(points[1, 0]-points[0, 0])*.5)
        arc = np.sqrt(np.clip(1-sx*sx, 0, 1))
        dy = neutral[:, 1]-center[1]
        depth = np.abs(neutral[:, 2]-(center[2]+.006*arc))
        surface = np.clip(1-depth/.014, 0, 1)*(skin[:, 23:25].sum(1)<.1)
        upper = np.exp(-((dy-.006*arc)/.008)**2)*arc*surface
        lower = np.exp(-((dy+.003*arc)/.006)**2)*arc*surface
        blink = np.zeros_like(neutral)
        blink[:, 1] = np.where(dy>=0, -np.minimum(dy, .009*upper), np.minimum(-dy, .006*lower))
        blink[:, 2] = .0015*np.maximum(upper, lower)
        blinks.append(blink)
        directions *= 1-np.clip(np.maximum(upper, lower)*1.5, 0, 1)[None, :, None]
    return neutral.astype(np.float32), np.concatenate((jaw[None], blinks, directions)).astype(np.float32)


class FacialRig:
    def __init__(self, archive, model_path):
        from .face_data import POINT_INDEX
        self.neutral, self.shapes = build(model_path)
        if archive.indices.max() >= len(self.neutral):
            raise ValueError('Facial capture topology differs from the rig.')
        anchors = np.einsum('pvc,pv->pc', self.neutral[archive.indices], archive.weights)
        width = np.linalg.norm(anchors[POINT_INDEX[263]]-anchors[POINT_INDEX[33]])
        if width < .01:
            raise ValueError('Facial eye spacing is invalid.')
        basis = np.einsum('kpvc,pv->kpc', self.shapes[:, archive.indices], archive.weights)[:, :, :2]/width
        design = basis[3:].reshape(100, -1).T.astype(np.float64)
        mapping = np.linalg.solve(design.T@design+.015**2*np.eye(100), design.T)
        coefficients = []
        for slot in range(len(archive.ids)):
            control = archive.values[slot, :, [archive.channels.index(n) for n in NAMES[:3]]].T
            target = archive.offsets[slot]-np.einsum('fk,kpc->fpc', control, basis[:3])
            expressions = np.clip(target.reshape(len(target), -1)@mapping.T, -3, 3)
            values = np.c_[control, expressions].astype(np.float32)
            values[~archive.valid[slot]] = 0
            coefficients.append(values)
        self.coefficients = np.asarray(coefficients)
        self.flat = self.shapes.reshape(len(NAMES), -1)
        self.key = None
        self.cached_delta = None

    def delta(self, slot, sample):
        key = slot, sample
        if self.key != key:
            self.cached_delta = (self.coefficients[slot, sample]@self.flat).reshape(-1, 3)
            self.key = key
        return self.cached_delta


def prepare(archive):
    if archive.binding_type != 'smplx':
        return
    from .models import BY_KEY
    archive.facial_rig = FacialRig(archive, BY_KEY['smplx'].path)


def apply(view, renderer, project, frame, person=None):
    """Set pre-skinning facial displacement for this actor and exact frame."""
    archive = view.face_archive
    rig = getattr(archive, 'facial_rig', None)
    if rig is None or not getattr(view, 'animate_face', True) or not project.is_relative_to(archive.root):
        renderer.set_face(None, None)
        return
    from .face_data import manifest
    if project not in view.face_manifests:
        view.face_manifests[project] = manifest(project)
    slot, sample, _ = archive.resolve(project, frame, person, view.face_manifests[project])
    if sample < 0:
        renderer.set_face(None, None)
    else:
        renderer.set_face(rig.delta(slot, sample), (id(rig), slot, sample))
