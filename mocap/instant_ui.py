"""InstantHMR controls and reconstruction in the existing desktop workspace."""
from PySide6.QtWidgets import QMessageBox


def sync(window):
    if window.model_choice.currentData()!='instanthmr':return
    window.find_person_button.hide()
    window.run_button.setToolTip('Reconstruct one fixed-camera person with InstantHMR on AMD.')
    window.export_action.setToolTip('Export the selected original or corrected native MHR skeleton as FBX.')
    window.run_button.setEnabled(not window.busy and not window.contact_saving)


def run(window):
    if window.busy or window.contact_saving:return
    try:
        from .instant_pipeline import configuration
        from .offline_jobs import single_root,write_jobs
        configuration()
        if not window.info or not window.video_path:raise ValueError('Open a video first.')
        start,end=window.processing_range()
        if not 4<=round((end-start)*30)<=1800:raise ValueError('Trim to 4–1800 frames (up to 60 seconds).')
        interpolation=window.selected_interpolation()
        if not window.ready_for_interpolation(interpolation):return
        root=window.workspace_root or single_root(window.video_path,window.info)
        _,jobs=write_jobs('instanthmr',dict(root=str(root),video=str(window.video_path),start=start,end=end,
            interpolation=interpolation,correct=window.motion_correction.isChecked(),correction=window.selected_correction_options()))
        window.start_jobs(jobs)
    except (OSError,ValueError,RuntimeError) as error:
        window.status.setText(str(error));window.log.append(str(error));QMessageBox.warning(window,'InstantHMR',str(error))
