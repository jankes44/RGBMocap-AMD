"""Shared options for exporting facial expression tracks beside motion files."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QWidget


class FaceExportControls(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.checkbox = QCheckBox('Export Face')
        self.checkbox.setToolTip('Save ARKit-style expressions from the source person beside the motion file.')
        layout.addWidget(self.checkbox)
        self.format = QComboBox()
        self.format.addItem('RGB MoCap Face (.txt)', 'txt')
        self.format.addItem('Unreal Live Link Face (.csv)', 'livelink_csv')
        self.format.setAccessibleName('Face export format')
        self.format.setToolTip('TXT includes tracking status and source timing. Unreal CSV is imported as a Level Sequence.')
        self.format.hide()
        self.checkbox.toggled.connect(self.format.setVisible)
        layout.addWidget(self.format, 1)
        self.smooth = QCheckBox('Smooth Face')
        self.smooth.setChecked(True)
        self.smooth.setToolTip('Use playback filtering, including saved Face Smoothing strength and spike/gap handling. Uncheck for raw capture values. Saved neutral-face calibration still applies.')
        self.smooth.hide()
        self.checkbox.toggled.connect(self.smooth.setVisible)
        layout.addWidget(self.smooth)
        self.rig = QCheckBox('Facial Rig Mesh')
        self.rig.setToolTip('Generic FBX only: include the SMPL-X character mesh with animated facial shape keys. Requires saved face capture and Blender. Turn off FBX Compatibility and the inserted reference frame.')
        self.rig.setChecked(False)
        self.rig.hide()
        from .amd_runtime import enabled
        self.checkbox.toggled.connect(lambda checked:self.rig.setVisible(checked and enabled()))
        layout.addWidget(self.rig)
        layout.addStretch(1)

    def options(self):
        return dict(export_face=self.checkbox.isChecked(), face_format=self.format.currentData(),
                    smooth_face=self.smooth.isChecked(),face_rig=self.checkbox.isChecked() and self.rig.isChecked())

    def controls(self):
        # Remembered by the export windows under the same names as options().
        return dict(export_face=self.checkbox, face_format=self.format, smooth_face=self.smooth,face_rig=self.rig)
