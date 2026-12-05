"""Desktop capabilities for the opt-in AMD installation."""
from .amd_runtime import enabled

def apply(window, defaults=False):
    if not enabled():
        return
    if defaults:
        window.setWindowTitle('RGB MoCap | AMD Motion Workspace')
        window.compute_mode.setCurrentIndex(window.compute_mode.findData('low_memory'))
        window.exmr_camera.setCurrentIndex(window.exmr_camera.findData(True))
    window.model_choice.setToolTip('AMD workflows: ExMR, GVHMR FP16, GVHMR FP32 and InstantHMR. GVHMR automatically estimates background camera rotation during reconstruction; metric camera translation is not recovered.')
    if hasattr(window,'video_overlay'):
        window.video_overlay.setToolTip('Show tracked people, observations and the selected skeleton. AMD GVHMR uses the original camera-space pose mapping for the video overlay; this is separate from the background camera path. World-space motion correction, including drift correction, can shift the overlay. Display only.')
    for control in (window.htd_refine,):
        control.setEnabled(False)
        if 'not available on AMD' not in control.text():
            control.setText(control.text()+' (not available on AMD)')
        control.setToolTip('This optional GVHMR refinement is not adapted to AMD yet.')
    window.handflow_refine.setToolTip('Track visible fingers with smoothed HaMeR poses and HandFlow fallback when detections are weak or missing. Uses detected hand orientation for wrists, with GVHMR fallback when unreliable; other body joints stay unchanged. Requires the HandFlow models. Reconstruct 3D to update existing results.')
    from .amd_runtime import correction_binary
    from .paths import ROOT
    if correction_binary(ROOT) is None:
        blocked = window.motion_correction.blockSignals(True)
        window.motion_correction.setChecked(False)
        window.motion_correction.blockSignals(blocked)
        window.motion_correction.setEnabled(False)
        window.motion_correction.setToolTip('Close the app and run Setup_AMD.cmd to install or repair contact correction.')
        window.correction_button.setEnabled(False)
        window.correction_controls.setEnabled(False)
    # These are the verified memory/camera settings for this installation.
    mamma = window.model_choice.currentData() == 'mamma'
    window.compute_mode.setCurrentIndex(window.compute_mode.findData('auto' if mamma else 'low_memory'))
    window.compute_mode.setEnabled(False)
    window.compute_mode.setToolTip(
        'MAMMA uses adaptive GPU loading to avoid excessive CPU offload RAM; GPU OOM recovery and Resource Safety remain enabled.'
        if mamma else 'Low Memory is selected for this AMD installation.')
