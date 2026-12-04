"""Lightweight correction settings shared by GUI, cache and CPU worker."""

PRESETS = {
    'weak': dict(confidence=.75, release=.75, minimum=.06, ramp=.16,
                 anchor_drift=.12, strength=.6, gap=0.),
    # Keep legacy contact thresholds, timing and strength. Solver defect fixes
    # are shared by all presets and may change the corrected pose.
    'normal': dict(confidence=.65, release=.65, minimum=.06, ramp=.1,
                   anchor_drift=.12, strength=1., gap=0.),
    'strong': dict(confidence=.65, release=.5, minimum=.06, ramp=.06,
                   anchor_drift=.20, strength=1., gap=.08),
}

DESCRIPTIONS = {
    'weak': 'Gentler locking; keeps more original foot movement. Contact position correction is 60%, with smooth transitions outside contacts.',
    'normal': 'Balanced foot locking. Full position holds in stable contacts, with adaptive transitions and smooth automatic travel handoffs. Inferred foot rotation is retained.',
    'strong': 'Firmer holds: keeps lower-confidence contacts and bridges brief grounded dropouts. Stable contacts use full position holds; automatic travel handoffs remain smooth. Avoid deliberate foot slides; inferred foot rotation is retained.',
}

MODES = {'flat': 'Flat Ground', 'multi_level': 'Multi Level'}
MODE_HELP = ('Flat Ground uses one correction floor. Multi Level keeps source elevation and locks each stance at its own 3D position. '
             'Use for stairs, slopes and climbing. It preserves inferred distal rotations and does not reconstruct terrain. Overhead hand contacts require manual timing.')


def correction_options(options=None):
    import math
    options = options or {}
    smoothing_ms = options.get('body_smoothing_ms',40)
    if smoothing_ms not in (40,60,80):
        raise ValueError('Body smoothing strength must be 40, 60 or 80 ms.')
    hand_ms = options.get('hand_smoothing_ms',40)
    if hand_ms not in (40,60,80):raise ValueError('Hand smoothing strength must be 40, 60 or 80 ms.')
    camera_mode=options.get('position_camera','auto')
    if camera_mode not in ('auto','stationary','moving'):raise ValueError('Unknown Video Position camera mode')
    drift=float(options.get('drift_strength',100))
    if not math.isfinite(drift) or not 0<=drift<=100:raise ValueError('Drift correction strength must be between 0 and 100%.')
    mode=options.get('mode','flat')
    if mode not in MODES:raise ValueError('Unknown Motion Correction mode: '+str(mode))
    preset = options.get('preset', 'normal')
    if preset not in PRESETS:
        raise ValueError('Unknown Motion Correction preset: ' + str(preset))
    auto = bool(options.get('auto_floor', True))
    floor = 0. if auto else float(options.get('floor', 0.))
    if not math.isfinite(floor):
        raise ValueError('Correction floor must be finite')
    pelvis = float(options.get('pelvis_offset', 0.))
    if not math.isfinite(pelvis) or abs(pelvis) > .25:
        raise ValueError('Pelvis height offset must be between -0.25 and +0.25 meters')
    return {'auto_floor': auto, 'floor': floor, 'preset': preset, 'pelvis_offset': pelvis, 'mode':mode, 'foot_lock':bool(options.get('foot_lock',True)), 'hand_lock':bool(options.get('hand_lock',False)),
            'body_contact':bool(options.get('body_contact',False)),
            **({'video_position':True} if options.get('video_position',False) else {}),
            **({'position_camera':camera_mode} if camera_mode!='auto' else {}),
            **({'drift_correction':True} if options.get('drift_correction',False) else {}),
            **({'drift_strength':drift} if drift!=100 else {}),
            **({'hand_smoothing':True} if options.get('hand_smoothing',False) else {}),
            **({'hand_smoothing_ms':int(hand_ms)} if hand_ms!=40 else {}),
            **({'body_smoothing':True} if options.get('body_smoothing',False) else {}),
            **({'body_smoothing_ms':int(smoothing_ms)} if smoothing_ms!=40 else {})}


def effective_options(project,state):
    """Per-actor locking preset, but a people group's floor is authoritative."""
    options=correction_options(state.get('correction',{}))
    from .scene_floor import scene_root,read_config
    root=scene_root(project,state)
    shared=read_config(root) if root is not None else None
    return {**options,**shared,'mode':shared.get('mode','flat')} if shared is not None else options
