"""Desktop capabilities for the opt-in AMD ExMR installation."""
from .amd_runtime import enabled

def apply(window, defaults=False):
    if not enabled():
        return
    if defaults:
        window.setWindowTitle('RGB MoCap | AMD Motion Workspace')
        window.model_choice.setCurrentIndex(window.model_choice.findData('exmr'))
        window.compute_mode.setCurrentIndex(window.compute_mode.findData('low_memory'))
        window.exmr_camera.setCurrentIndex(window.exmr_camera.findData(True))
    window.model_choice.setToolTip('ExMR is installed and supported by this AMD profile.')
    for i in range(window.model_choice.count()):
        item = window.model_choice.model().item(i)
        if item is not None:
            item.setEnabled(window.model_choice.itemData(i) == 'exmr')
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
    window.compute_mode.setCurrentIndex(window.compute_mode.findData('low_memory'))
    window.compute_mode.setEnabled(False)
    window.compute_mode.setToolTip('Low Memory is selected for this AMD installation.')
