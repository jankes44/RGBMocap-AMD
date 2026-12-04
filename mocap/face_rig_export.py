"""Attach the local SMPL-X facial mesh to a staged generic FBX using Blender."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


def source_surface(packed, frame, shapes):
    """Use the native preview surface, never the legacy rebound display mesh."""
    count = shapes.shape[1]
    n = count*3
    skin = packed[n*507:].reshape(count, 55)
    posed = (packed[:n] + frame[1366:1386]@packed[n:n*21].reshape(20, n)
             + frame[880:1366]@packed[n*21:n*507].reshape(486, n)).reshape(count, 3)
    transforms = (skin@frame[:880].reshape(55, 16)).reshape(count, 4, 4)
    rotation = transforms[:, :3, :3]
    vertices = np.einsum('vij,vj->vi', rotation, posed)+transforms[:, :3, 3]+frame[1386:1389]
    return vertices, np.einsum('vij,kvj->kvi', rotation, shapes), skin


def attach(source, project, kind, row, transform, emit):
    from .face_data import FaceArchive, root_for
    from .face_neutral import expression_values, neutral_frames
    from .face_smoothing import prepare_archive
    from .face_rig import FacialRig, NAMES
    from .models import BY_KEY
    from .rig_mesh import JOINT_SOURCE
    from .result_artifacts import file_stat
    from .blend_support import build, Inputs
    source, project = Path(source), Path(project)
    if row.get('fbx_compatibility'):
        raise ValueError('Turn off armature-only FBX Compatibility when exporting a facial rig mesh.')
    root = root_for(project)
    capture = root/'face_capture.npz'
    stamp = file_stat(capture)
    inputs = Inputs()
    inputs.track(capture)
    inputs.track(BY_KEY['smplx'].path)
    calibration_path = root/'face_neutral.json'
    calibration_stamp = file_stat(calibration_path) if calibration_path.exists() else None
    from .face_filter import settings as face_filter_settings
    filter_settings=face_filter_settings(root)
    archive = prepare_archive(root)
    if archive.binding_type != 'smplx':
        raise ValueError('Facial rig FBX currently requires an SMPL-X source mesh.')
    # Match the user's face smoothing/neutral settings, including raw export.
    if not row.get('smooth_face', True):
        archive = FaceArchive(root)
        calibration = neutral_frames(archive)
        for slot, person in enumerate(archive.ids):
            archive.values[slot] = expression_values(archive, slot, smooth=False, frames=calibration)
            if person in calibration:
                archive.offsets[slot] -= archive.offsets[slot, calibration[person]].copy()
        rig = FacialRig(archive, BY_KEY['smplx'].path)
    else:
        rig = getattr(archive, 'facial_rig', None) or FacialRig(archive, BY_KEY['smplx'].path)
    info = json.loads(inputs.track(project/(kind+'_mixamo.json')).read_text(encoding='utf-8'))
    metadata = json.loads(inputs.track(project/(kind+'_mesh.json')).read_text(encoding='utf-8'))
    state = json.loads(inputs.track(project/'project.json').read_text(encoding='utf-8'))
    with np.load(inputs.track(metadata['asset'])) as data:
        packed, faces = data['packed'], data['faces']
    frames = np.load(inputs.track(project/metadata['frames_file']), mmap_mode='r')
    frame = frames[0].copy()
    frames._mmap.close()
    count = rig.shapes.shape[1]
    neutral, shapes, skin = source_surface(packed, frame, rig.shapes)
    weights = np.zeros((count,52),np.float32)
    weights[:, :] = skin[:, list(JOINT_SOURCE)]
    weights[:,15] += skin[:,22:25].sum(1)
    transform = np.asarray(transform)
    neutral = neutral@transform[:3,:3].T+transform[:3,3]
    shapes = shapes@transform[:3,:3].T
    coefficients = np.zeros((info['frames'],len(NAMES)),np.float32)
    for i in range(len(coefficients)):
        slot,sample,_ = archive.resolve(project,i,state=state)
        if sample>=0:coefficients[i]=rig.coefficients[slot,sample]
    if row.get('prepend_tpose'):
        raise ValueError('Facial rig FBX currently exports the captured take without an inserted reference frame.')
    with TemporaryDirectory(prefix='.rgbmocap-face-',dir=source.parent) as temp:
        work=Path(temp)
        import shutil
        shutil.copy2(source,work/'source.fbx')
        np.savez(work/'face.npz',neutral=neutral,shapes=shapes,weights=weights,faces=faces,coefficients=coefficients)
        (work/'face.json').write_text(json.dumps(dict(bones=info['names'],shapes=NAMES,fps=info['fps'])),encoding='utf-8')
        build(work,'face_rig_scene.py',emit,'save_fbx')
        inputs.verify()
        if face_filter_settings(root)!=filter_settings:raise ValueError('Face smoothing changed during export; retry.')
        if (file_stat(calibration_path) if calibration_path.exists() else None) != calibration_stamp:
            raise ValueError('Neutral face calibration changed during export; retry.')
        if file_stat(capture)!=stamp:
            raise ValueError('Facial capture changed during export; retry.')
        output=work/'facial.fbx'
        if not output.is_file():raise RuntimeError('Blender did not produce the facial rig FBX.')
        os.replace(output,source)
