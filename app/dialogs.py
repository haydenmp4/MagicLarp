from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QComboBox, QCheckBox,
    QLineEdit, QPushButton, QFileDialog, QColorDialog, QSpinBox, QHBoxLayout, QLabel)
from PySide6.QtGui import QColor
from app.runtime import MODELS, model_path
from app.segmentation import Settings
from app.export import formats


def combo(items, current):
    box = QComboBox()
    box.addItems(items)
    box.setCurrentText(str(current))
    return box


def field(text):
    return QLineEdit(text)


def buttons(dialog, form, label):
    row = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    row.button(QDialogButtonBox.Ok).setText(label)
    row.accepted.connect(dialog.accept)
    row.rejected.connect(dialog.reject)
    form.addRow(row)


class Preferences(QDialog):
    def __init__(self,parent,config):
        super().__init__(parent)
        self.setWindowTitle("Inference settings")
        f = QFormLayout(self)
        preset = combo(["Custom","Fast","Balanced","Quality"],"Custom")
        self.model = combo(list(MODELS),config.model)
        self.size = combo(["512","768","1024"],config.size)
        self.cpu = QCheckBox("Force CPU")
        self.cpu.setChecked(config.cpu)
        f.addRow("Preset",preset)
        f.addRow("SAM 2.1",self.model)
        f.addRow("Inference size",self.size)
        f.addRow(self.cpu)
        info = QLabel()
        f.addRow(info)
        def refresh():
            installed = model_path(self.model.currentText()).exists()
            info.setText("Available locally" if installed else "Apply to download this model from Meta")
        def choose(i):
            if i:
                self.model.setCurrentText(["","Tiny","Small","Base Plus"][i])
                self.size.setCurrentIndex(i-1)
        preset.currentIndexChanged.connect(choose)
        self.model.currentTextChanged.connect(refresh)
        refresh()
        buttons(self,f,"Apply")

    def value(self):
        return Settings(self.model.currentText(),int(self.size.currentText()),self.cpu.isChecked())


class Delivery(QDialog):
    def __init__(self,parent,project):
        super().__init__(parent)
        self.setWindowTitle("Export visible subjects")
        self.setMinimumWidth(470)
        f = QFormLayout(self)
        opts = project.export
        self.directory = field(opts.get("directory",""))
        self.name = field(opts.get("name","Matte"))
        options = formats(project.clip)
        self.kind = combo(options,opts.get("format",options[0]))
        self.background = field(opts.get("background",""))
        self.color = opts.get("color",[20,25,32])
        self.swatch = QPushButton()
        self.swatch.clicked.connect(self.pick)
        self.swatch.setText(QColor(*self.color).name())
        self.individual = QCheckBox("Separate folder for each visible object")
        self.individual.setChecked(opts.get("individual",False))
        self.audio = QCheckBox("Include source audio if present")
        self.audio.setChecked(opts.get("audio",False))
        self.rate = field(opts.get("rate",""))
        self.rate.setPlaceholderText(f"Source   ·   {project.clip.rate}")
        f.addRow("Format",self.kind)
        f.addRow("Folder",self.path_row(self.directory,True))
        f.addRow("Name",self.name)
        if not project.clip.still:
            f.addRow("Frame range",QLabel(f"{project.start} – {project.end}   /   set with In and Out"))
            f.addRow("Rate",self.rate)
        row = QHBoxLayout()
        self.w,self.h = QSpinBox(),QSpinBox()
        for spin,value in zip((self.w,self.h),opts.get("size") or [project.clip.width,project.clip.height]):
            spin.setRange(1,8192)
            spin.setValue(value)
            row.addWidget(spin)
        f.addRow("Output pixels",row)
        f.addRow(self.individual)
        if not project.clip.still:
            f.addRow(self.audio)
        f.addRow("Solid color",self.swatch)
        bgrow = self.path_row(self.background,False)
        f.addRow("Background",bgrow)
        warning = QLabel()
        warning.setWordWrap(True)
        f.addRow(warning)
        def update():
            k = self.kind.currentText()
            self.audio.setEnabled("MOV" in k)
            self.swatch.setEnabled("Solid" in k)
            for i in range(2):
                bgrow.itemAt(i).widget().setEnabled(k.startswith(("Image","Video")))
            warning.setText("Video source   ·   ProRes MOV, BT.709, constant frame rate."
                            if "MOV" in k else "Still image   ·   One PNG per output.")
        self.kind.currentTextChanged.connect(update)
        update()
        buttons(self,f,"Export")

    def pick(self):
        value = QColorDialog.getColor(QColor(*self.color),self)
        if value.isValid():
            self.color = list(value.getRgb()[:3])
            self.swatch.setText(value.name())

    def path_row(self,edit,folder):
        layout = QHBoxLayout()
        layout.addWidget(edit)
        btn = QPushButton("Browse")
        def choose():
            text = QFileDialog.getExistingDirectory(self) if folder else QFileDialog.getOpenFileName(self)[0]
            if text:
                edit.setText(text)
        btn.clicked.connect(choose)
        layout.addWidget(btn)
        return layout

    def value(self):
        return dict(name=self.name.text(),format=self.kind.currentText(),directory=self.directory.text(),
                    background=self.background.text(),color=self.color,individual=self.individual.isChecked(),
                    rate=self.rate.text().strip(),size=[self.w.value(),self.h.value()],audio=self.audio.isChecked())
