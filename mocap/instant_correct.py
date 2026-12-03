"""Generation-safe native MHR contact correction and surface bake."""
import json,re,uuid
from pathlib import Path
from .instant_result import ASSET,FPS,JOINT_COUNT,MESH,POSE,PARAMETERS,RECEIPT,current,load_rig,manifest
from .result_artifacts import file_stat
from .storage import atomic_json
KIND='corrected_initial'
RECORD='mhr-correction.json'
STAGE='instant_correct'


def run(project, emit):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from .instant_geometry import engine, BODY
    from .instant_contact_solver import solve, PARENTS, SOLVED_ROLES, surface_report
    from .gemx_correct import sole_groups, sample_surface, body_plan
    from .correction_settings import correction_options
    from .foot_contacts import contact_revision
    if not current(project):raise ValueError('InstantHMR original result is unavailable')
    torch.set_num_threads(6)
    state=manifest(project);options=correction_options(state.get('correction'))
    source=file_stat(project/RECEIPT);revision=contact_revision(project,'initial')
    observations={name:file_stat(project/name) for name in ('motion.npz','tracking.npz')}
    folder=project/'mhr-corrections'/uuid.uuid4().hex;folder.mkdir(parents=True)
    body,names,parents=engine();rig=load_rig(project);ids=[names.index(name) for name in BODY]
    raw=np.load(project/POSE,mmap_mode='r');surface=np.load(project/MESH,mmap_mode='r')
    with np.load(project/PARAMETERS) as data:
        shape=data['shape_params'];states=data['states'];translation=data['translation'];neutral=data['neutral']
    with torch.inference_mode():
        neutral_state=body.skeleton(torch.from_numpy(neutral))
        vertices=body.skin(neutral_state,torch.from_numpy(shape[:1]))[0].numpy()*.01
    vertices+=rig['rest'][0,:3,3]-neutral_state[0,0,:3].numpy()*.01
    rest=rig['rest'][ids,:3,3];groups=sole_groups(vertices,rest);probes=sample_surface(surface,groups)
    palms=np.array([.65*(rig['rest'][[names.index(side+'_'+digit+'1') for digit in ('index','middle','ring','pinky')],:3,3].mean(0)-rest[hand])+[0.,-.012,0.] for side,hand in [('l',20),('r',21)]],np.float32)
    weights=np.zeros((18439,127),np.float32)
    skin_ids=body.skin_joint.numpy();skin_weights=body.skin_weight.numpy()
    for k in range(skin_ids.shape[1]):np.add.at(weights,(np.arange(18439),skin_ids[:,k]),skin_weights[:,k])
    plan=folder/'plan.npz';solution=folder/'solve.npz';report_path=folder/'report.json'
    inputs=dict(probes=probes,palms=palms)
    if options['body_contact']:inputs.update(body_plan(vertices,surface,weights,parents,ids,rest))
    np.savez(plan,**inputs);solve(project,plan,solution,report_path,emit)
    report=json.loads(report_path.read_text(encoding='utf-8'))
    with np.load(solution) as solved:local=solved['local'];shift=solved['shift']
    canonical=local.copy()
    for j in range(1,22):canonical[:,j]=canonical[:,PARENTS[j]]@local[:,j]
    targets={ids[j]:canonical[:,j]@rig['rest'][ids[j],:3,:3] for j in (0,*SOLVED_ROLES)}
    pose=np.lib.format.open_memmap(folder/POSE,'w+',dtype='float32',shape=raw.shape)
    mesh=np.lib.format.open_memmap(folder/MESH,'w+',dtype='float32',shape=surface.shape)
    try:
        with torch.inference_mode():
            for first in range(0,len(raw),8):
                stop=min(first+8,len(raw));old=np.asarray(raw[first:stop]);new=old.copy()
                new[:,0,:3,3]+=shift[first:stop]
                for j,p in enumerate(parents):
                    if p<0:continue
                    old_parent=old[:,p,:3,:3]
                    offset=np.einsum('nji,nj->ni',old_parent,old[:,j,:3,3]-old[:,p,:3,3])
                    new[:,j,:3,3]=new[:,p,:3,3]+np.einsum('nij,nj->ni',new[:,p,:3,:3],offset)
                    new[:,j,:3,:3]=targets[j][first:stop] if j in targets else new[:,p,:3,:3]@old_parent.swapaxes(-1,-2)@old[:,j,:3,:3]
                updated=states[first:stop].copy()
                updated[:,:,:3]=(new[:,:,:3,3]-translation[first:stop,None,:])*100
                updated[:,:,3:7]=Rotation.from_matrix(new[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(-1,127,4)
                baked=body.skin(torch.from_numpy(updated),torch.from_numpy(shape[first:stop])).numpy()*.01+translation[first:stop,None,:]
                if not np.isfinite(baked).all() or not np.isfinite(new).all():raise ValueError('Non-finite corrected MHR geometry')
                pose[first:stop]=new;mesh[first:stop]=baked
                emit('progress',stage=STAGE,current=stop,total=len(raw),message='Baking corrected native MHR skeleton and mesh')
        report.update(surface_report(probes,sample_surface(mesh,groups),report,FPS))
    finally:
        pose.flush();mesh.flush();pose._mmap.close();mesh._mmap.close();raw._mmap.close();surface._mmap.close()
    if source!=file_stat(project/RECEIPT) or revision!=contact_revision(project,'initial') or options!=correction_options(manifest(project).get('correction')) or any(file_stat(project/name)!=stamp for name,stamp in observations.items()):
        raise ValueError('Correction inputs changed; original and previous correction were preserved')
    atomic_json(project/RECORD,dict(version=2,generation=folder.name,source=source,revision=revision,observations=observations,
        options=options,report=report,outputs={name:file_stat(folder/name) for name in (POSE,MESH)}))
    return project/RECORD

def selected(project, ignore_contacts=False, ignore_options=False):
    from .correction_settings import correction_options
    from .foot_contacts import contact_revision

    project = Path(project).resolve()
    try:
        receipt = project / RECORD
        if receipt.stat().st_size > 4 * 1024**2:
            return None
        record = json.loads(receipt.read_text(encoding='utf-8'))
        generation = record['generation']
        parent = project / 'mhr-corrections'
        folder = parent / generation
        if (record['version'] not in (1,2) or not re.fullmatch('[0-9a-f]{32}', generation)
                or folder.resolve() != folder
                or not current(project) or record['source'] != file_stat(project / RECEIPT)
                or (not ignore_options and correction_options(record['options']) != correction_options(manifest(project).get('correction')))
                or (not ignore_contacts and record['revision'] != contact_revision(project, 'initial'))
                or set(record['outputs']) != {POSE, MESH}
                or any(file_stat(folder / name) != stamp for name, stamp in record['outputs'].items())):
            return None
        if record['version']==2 and (set(record['observations'])!={'motion.npz','tracking.npz'} or any(file_stat(project/name)!=stamp for name,stamp in record['observations'].items())):
            return None
        return folder, record
    except (OSError, KeyError, TypeError, ValueError):
        return None


def context(project, state):
    return dict(frames=state['frames'], fps=FPS, sources={POSE: file_stat(project / POSE), MESH: file_stat(project / MESH)})


def contact_track(project, record, state):
    from .body_contact_overlay import track_from_report
    from .foot_contacts import read_contact_edits, segment_ranges, timeline_timing

    source = context(project, state)
    report = record['report']
    feet = report['segments']
    hand = report['hand_lock']
    generated = segment_ranges(feet) + segment_ranges(hand['segments'])
    automatic = report['automatic_ranges'] + hand['automatic']
    edited, body, revision, warning = read_contact_edits(project, 'initial', source)
    timing = timeline_timing(report, source['frames'], generated, automatic, edited, body, revision, record['revision'])
    levels = [[[s['start'], s['end'], s['anchor'][1]] for s in feet if s['foot'] == side] for side in range(2)]
    return dict(**timing, context=source, revision=revision, applied_revision=record['revision'],
                warning=warning, mode=report['mode'], levels=levels,
                body_contacts=track_from_report(report),
                level_starts=[[start for start, _, _ in side] for side in levels])
