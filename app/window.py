from copy import deepcopy
from pathlib import Path
import logging
import time
import cv2
import numpy as np
import torch
from PySide6.QtCore import Qt, QTimer, Slot, QPointF
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QScrollArea,
    QSplitter, QPushButton, QButtonGroup, QSlider, QLabel, QSpinBox, QListWidget,
    QListWidgetItem, QFileDialog, QMessageBox, QInputDialog, QProgressBar, QCheckBox)
from app.dialogs import Preferences, Delivery, combo
from app.project import Project, Object, HOME, get
from app.refinement import CONTROLS, VIEWS
from app.preview import PreviewThread
from app.runtime import checkpoint
from app.segmentation import Engine, Settings
from app.tracking import track
from app.video import Clip
from app.viewer import Viewer
from app.timeline import Timeline, thumbnails
from app.workers import Job
from app.export import export

RECOVERY = HOME / "autosave.maskflow"
MEDIA = "Media (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mxf *.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*)"


def row(parent):
    layout = QHBoxLayout()
    layout.setSpacing(6)
    parent.addLayout(layout)
    return layout


def label(layout,text,name=""):
    w = QLabel(text)
    w.setObjectName(name)
    layout.addWidget(w)
    return w


def button(layout,text,action,shortcut="",primary=False):
    b = QPushButton(text)
    b.clicked.connect(lambda: action())
    b.setToolTip(text + ("   ·   "+shortcut if shortcut else ""))
    if shortcut:
        b.setShortcut(QKeySequence(shortcut))
    if primary:
        b.setObjectName("primary")
    layout.addWidget(b)
    return b


def spin(layout,minimum,maximum,value):
    w = QSpinBox()
    w.setRange(minimum,maximum)
    w.setValue(value)
    w.setKeyboardTracking(False)
    layout.addWidget(w)
    return w


def slider(layout,low,high,initial):
    w = QSlider(Qt.Horizontal)
    w.setRange(low,high)
    w.setValue(initial)
    layout.addWidget(w)
    return w


def panel():
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setContentsMargins(8,6,8,6)
    return w,layout


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Magic Larp")
        self.setAcceptDrops(True)
        self.resize(1500,960)
        self.setMinimumSize(1050,680)
        self.setStyleSheet(Path(__file__).with_name("style.qss").read_text())
        self.engine = Engine()
        self.settings = Settings()
        self.project = self.path = self.job = self.render = self.strip_job = None
        self.pending = self.closing = self.dirty = self.syncing = False
        self.history, self.future = [], []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.autosave = QTimer(self)
        self.autosave.timeout.connect(self.backup)
        self.autosave.start(15000)
        self.gpu_timer = QTimer(self)
        self.gpu_timer.timeout.connect(self.monitor)
        self.gpu_timer.start(3000)
        body, layout = panel()
        self.setCentralWidget(body)
        top = row(layout)
        label(top,"◈  Magic Larp","brand")
        self.new = button(top,"New",self.reset,"Ctrl+N")
        self.open = button(top,"Open",self.open_project,"Ctrl+O")
        self.save = button(top,"Save",self.save_project,"Ctrl+S")
        self.import_btn = button(top,"Import media",self.browse,"Ctrl+I")
        self.undo_btn = button(top,"Undo",lambda:self.undo(False),"Ctrl+Z")
        self.redo_btn = button(top,"Redo",lambda:self.undo(True),"Ctrl+Y")
        top.addStretch()
        self.gpu = label(top,"","status")
        self.preferences = button(top,"Settings",self.configure)
        self.deliver = button(top,"Export",self.deliver_masks,"Ctrl+E",True)
        self.workspace = QSplitter(Qt.Horizontal)
        layout.addWidget(self.workspace,1)
        tools, toolbox = panel()
        self.workspace.addWidget(tools)
        tools.setFixedWidth(98)
        self.toolgroup = QButtonGroup(self)
        for name,key in zip(("Add","Remove","Box","Paint","Erase","Pan","Zoom"),"PNBREHZ"):
            b = button(toolbox,name,lambda n=name:setattr(self.viewer,"tool",n),key)
            b.setCheckable(True)
            b.setChecked(name=="Add")
            self.toolgroup.addButton(b)
        label(toolbox,"RADIUS","heading")
        self.radius = spin(toolbox,1,250,12)
        self.radius.valueChanged.connect(lambda n:setattr(self.viewer,"radius",n))
        toolbox.addStretch()
        center, work = panel()
        self.workspace.addWidget(center)
        bar = row(work)
        self.view = combo(VIEWS,"Overlay")
        self.view.currentTextChanged.connect(self.refresh)
        bar.addWidget(self.view)
        label(bar,"Tint")
        self.tint = slider(bar,0,100,48)
        self.tint.valueChanged.connect(self.refresh)
        button(bar,"Fit",lambda:self.viewer.fit(),"F")
        button(bar,"Full",self.fullscreen,"F11")
        self.viewer = Viewer()
        work.addWidget(self.viewer,1)
        self.decoder = PreviewThread()
        self.decoder.ready.connect(self.display)
        self.decoder.failed.connect(self.preview_failed)
        self.decoder.start()
        self.viewer.browse.connect(self.browse)
        self.viewer.fullscreen.connect(self.fullscreen)
        self.viewer.edit.connect(self.edit)
        self.hint = label(work,"Add selects   ·   Remove or right-click subtracts   ·   Shift + click deletes a dot")
        self.hint.setWordWrap(True)
        self.inspector = QScrollArea()
        self.inspector.setWidgetResizable(True)
        self.inspector.setMinimumWidth(322)
        properties, props = panel()
        self.inspector.setWidget(properties)
        self.workspace.addWidget(self.inspector)
        self.workspace.setSizes([98,1050,330])
        self.workspace.setStretchFactor(1,1)
        self.workspace.setChildrenCollapsible(False)
        label(props,"SUBJECTS    /    CHECK TO SHOW","heading")
        self.objects = QListWidget()
        self.objects.setFixedHeight(98)
        self.objects.currentRowChanged.connect(self.select)
        self.objects.itemChanged.connect(self.visibility)
        self.objects.itemDoubleClicked.connect(self.rename)
        props.addWidget(self.objects)
        actions = row(props)
        button(actions,"+ Add",self.add_object)
        button(actions,"Rename",self.rename)
        button(actions,"Delete",self.delete_object)
        label(props,"TRACK FROM PLAYHEAD","heading")
        directions = row(props)
        self.tracking_buttons = []
        for text,d in [("← Back","back"),("Both","both"),("Forward →","forward")]:
            self.tracking_buttons.append(button(directions,text,lambda d=d:self.propagate(d)))
        clear = row(props)
        button(clear,"Clear frame",lambda:self.edit("Clear",None))
        button(clear,"Clear track",self.clear_track)
        options = row(props)
        self.invert = QCheckBox("Invert")
        self.invert.toggled.connect(lambda v:self.effect("Invert",v))
        options.addWidget(self.invert)
        button(options,"Reset adjustments",self.reset_fx)
        label(props,"REFINEMENT    /    SOURCE PIXELS","heading")
        self.controls = {}
        for name,(low,high,initial) in CONTROLS.items():
            line = row(props)
            label(line,name).setMinimumWidth(98)
            bar = slider(line,low,high,initial)
            value = spin(line,low,high,initial)
            value.setFixedWidth(78)
            bar.valueChanged.connect(value.setValue)
            value.valueChanged.connect(bar.setValue)
            value.valueChanged.connect(lambda v,n=name:self.effect(n,v))
            self.controls[name] = value
        props.addStretch()
        self.transport = row(layout)
        nav = self.transport
        button(nav,"|‹",lambda:self.seek(0),"Home")
        button(nav,"‹",lambda:self.step(-1),"Left")
        self.play = button(nav,"Play",self.toggle,"Space")
        button(nav,"›",lambda:self.step(1),"Right")
        self.position = spin(nav,0,0,0)
        self.position.setMinimumWidth(90)
        self.position.valueChanged.connect(self.seek)
        self.clock = label(nav,"00:00:00.000")
        nav.addStretch()
        button(nav,"In",lambda:self.bound(True),"I")
        self.start = spin(nav,0,0,0)
        button(nav,"Out",lambda:self.bound(False),"O")
        self.end = spin(nav,0,0,0)
        self.start.valueChanged.connect(self.bounds)
        self.end.valueChanged.connect(self.bounds)
        button(nav,"Entire clip",self.entire)
        label(nav,"Scale")
        self.scale = slider(nav,1,20,1)
        self.scale.setMaximumWidth(120)
        self.scale.valueChanged.connect(self.timeline_size)
        self.scroller = QScrollArea()
        self.scroller.setFixedHeight(146)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)
        self.scroller.setWidget(self.timeline)
        self.scroller.setWidgetResizable(True)
        layout.addWidget(self.scroller)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(4)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        bottom = row(layout)
        self.status = label(bottom,"Ready   ·   SAM 2.1 Small","status")
        bottom.addStretch()
        self.pause = button(bottom,"Pause",self.pause_task)
        self.cancel = button(bottom,"Stop",self.cancel_task)
        self.shortcuts = []
        for key,fn in [("Escape",self.escape),("Ctrl+Shift+S",lambda:self.save_project(True))]:
            sc = QShortcut(QKeySequence(key),self)
            sc.activated.connect(fn)
            self.shortcuts.append(sc)
        self.monitor()
        self.sync()

    def monitor(self):
        if torch.cuda.is_available() and not self.settings.cpu:
            free,total = torch.cuda.mem_get_info()
            self.gpu.setText(f"{torch.cuda.get_device_name().replace('NVIDIA GeForce ','')}   ·   {(total-free)/2**30:.1f} / {total/2**30:.1f} GB")
        else:
            self.gpu.setText("CPU")

    def fullscreen(self):
        if self.viewer.isWindow():
            self.viewer.showNormal()
            self.viewer.setParent(self.workspace.widget(1))
            self.workspace.widget(1).layout().insertWidget(1,self.viewer,1)
            self.viewer.show()
        else:
            self.viewer.setParent(None)
            self.viewer.setWindowFlags(Qt.Window)
            if not hasattr(self.viewer,"exit_key"):
                self.viewer.exit_key = QShortcut(QKeySequence("Escape"),self.viewer)
                self.viewer.exit_key.activated.connect(self.fullscreen)
                self.viewer.full_key = QShortcut(QKeySequence("F11"),self.viewer)
                self.viewer.full_key.activated.connect(self.fullscreen)
            self.viewer.showFullScreen()

    def escape(self):
        if self.viewer.isWindow():
            self.fullscreen()
        else:
            self.cancel_task()

    def message(self, text):
        self.status.setToolTip(text)
        self.status.setText(self.status.fontMetrics().elidedText(text, Qt.ElideMiddle, max(420,self.width()-230)))

    def error(self, text):
        self.message(text)
        if not self.closing:
            QMessageBox.warning(self,"Magic Larp",text)

    def start_job(self, text, function, result=None, update=None, pause=False):
        if self.job:
            return
        self.stop_play()
        self.message(text)
        self.progress.setRange(0,0)
        self.job = Job(function)
        self.job.status.connect(self.message)
        self.job.failed.connect(self.error)
        if result:
            self.job.result.connect(result)
        if update:
            self.job.update.connect(update)
        self.job.finished.connect(self.finished)
        self.enable()
        self.pause.setEnabled(pause)
        self.job.start()

    def enable(self):
        idle, loaded = self.job is None, self.project is not None
        for b in (self.new,self.open,self.import_btn,self.preferences):
            b.setEnabled(idle)
        for b in (self.save,self.deliver,self.inspector,self.play):
            b.setEnabled(loaded and idle)
        for b in (*self.tracking_buttons,self.play):
            b.setEnabled(loaded and idle and not self.project.clip.still)
        self.undo_btn.setEnabled(idle and bool(self.history))
        self.redo_btn.setEnabled(idle and bool(self.future))
        self.cancel.setEnabled(not idle)
        self.pause.setEnabled(False)

    @Slot()
    def finished(self):
        self.job.deleteLater()
        self.job = None
        self.progress.setRange(0,100)
        self.progress.setValue(0)
        self.pause.setText("Pause")
        self.enable()
        self.refresh()
        self.backup()

    def pause_task(self):
        if self.job:
            event = self.job.control.pause
            if event.is_set():
                event.clear()
            else:
                event.set()
            self.pause.setText("Resume" if event.is_set() else "Pause")

    def cancel_task(self):
        if self.job:
            self.job.control.stop.set()
            self.message("Stopping after the current operation…")

    def confirm(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self,"Unsaved project","Save changes before continuing?",
                                      QMessageBox.Save|QMessageBox.Discard|QMessageBox.Cancel)
        return answer == QMessageBox.Discard or (answer==QMessageBox.Save and self.save_project())

    def reset(self):
        if self.confirm():
            self.install(None)
            self.discard_backup()

    def install(self, project, path=None):
        self.stop_play()
        self.project, self.path = project, path
        self.dirty = False
        self.history.clear()
        self.future.clear()
        self.timeline.project = project
        self.timeline.thumbs = []
        self.viewer.fit()
        self.viewer.image = type(self.viewer.image)()
        self.viewer.update()
        self.scale.setValue(1)
        if project:
            self.settings = project.settings
            clip = project.clip
            self.setWindowTitle(f"Magic Larp   /   {Path(clip.path).name}")
            self.message(f"{clip.width} × {clip.height}   ·   {clip.fps:.3f} fps{'   ·   VFR' if clip.vfr else ''}   ·   {len(clip.pts):,} frames   ·   {project.settings.model}")
            if clip.still:
                self.message(f"{clip.width} × {clip.height}   ·   Still image   ·   PNG output")
        else:
            self.setWindowTitle("Magic Larp")
            self.message("Ready")
        self.sync()
        self.load_strip()

    def load_strip(self):
        if self.strip_job:
            self.strip_job.control.stop.set()
            return
        if self.project and not self.closing:
            clip = self.project.clip
            self.strip_job = Job(lambda job:(clip,thumbnails(job,clip)))
            self.strip_job.result.connect(self.strip_result)
            self.strip_job.finished.connect(self.strip_finished)
            self.strip_job.start()

    def strip_result(self, data):
        if self.project and self.project.clip is data[0]:
            self.timeline.thumbs = data[1]
            self.timeline.update()

    def strip_finished(self):
        cancelled = self.strip_job.control.stop.is_set()
        self.strip_job.deleteLater()
        self.strip_job = None
        if cancelled:
            self.load_strip()

    def browse(self):
        if not self.job:
            path = QFileDialog.getOpenFileName(self,"Import media","",MEDIA)[0]
            if path:
                self.import_video(path)

    def import_video(self,path):
        if self.confirm():
            def load(job):
                clip = Clip.open(path, job.control.check, job.status.emit)
                job.control.check()
                return Project(clip, self.settings)
            self.start_job("Indexing video…",load,self.imported)

    def imported(self,project):
        self.install(project)
        self.dirty = True

    def dragEnterEvent(self,event):
        if not self.job and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self,event):
        path = event.mimeData().urls()[0].toLocalFile()
        if path and not self.job:
            if path.endswith(".maskflow"):
                self.open_project(path)
            else:
                self.import_video(path)

    def open_project(self,path=None):
        if self.job or not self.confirm():
            return
        path = path or QFileDialog.getOpenFileName(self,"Open project","","Magic Larp (*.maskflow)")[0]
        if not path:
            return
        try:
            pr = Project.load(Path(path))
            source = pr.clip.path
            if not Path(source).is_file():
                source = QFileDialog.getOpenFileName(self,"Locate missing video","",MEDIA)[0]
                if not source:
                    return
            def reopen(job):
                pr.relink(source,check=job.control.check,report=job.status.emit)
                return pr,Path(path)
            self.start_job("Checking source alignment…",reopen,self.reopened)
        except Exception as exc:
            self.error(str(exc))

    def reopened(self,data):
        project,path = data
        self.install(project,None if path==RECOVERY else path)
        self.dirty = path==RECOVERY

    def save_project(self,choose=False):
        if self.job or not self.project:
            return False
        path = self.path
        if choose or not path:
            name = QFileDialog.getSaveFileName(self,"Save project","","Magic Larp (*.maskflow)")[0]
            if not name:
                return False
            path = Path(name).with_suffix(".maskflow")
        try:
            self.project.save(path)
            self.path = path
            self.dirty = False
            self.discard_backup()
            self.message(f"Saved   ·   {path}")
            return True
        except Exception as exc:
            self.error(str(exc))
            return False

    def backup(self):
        if self.project and self.dirty:
            try:
                self.project.save(RECOVERY)
            except OSError as exc:
                self.message(f"Autosave failed   ·   {exc}")

    def discard_backup(self):
        try:
            RECOVERY.unlink(missing_ok=True)
        except OSError:
            logging.exception("Could not remove recovery file")

    def recover(self):
        if RECOVERY.exists() and QMessageBox.question(self,"Recovery","Reopen the last autosave?")==QMessageBox.Yes:
            self.open_project(RECOVERY)

    def closeEvent(self,event):
        self.stop_play()
        if self.job or self.strip_job or self.render:
            event.ignore()
            self.closing = True
            self.cancel_task()
            if self.strip_job:
                self.strip_job.control.stop.set()
            QTimer.singleShot(150,self.close)
            return
        self.closing = False
        if self.confirm():
            if self.viewer.isWindow():
                self.fullscreen()
            self.decoder.stop()
            self.decoder.wait()
            self.discard_backup()
            event.accept()
        else:
            event.ignore()

    def sync(self):
        self.syncing = True
        p = self.project
        self.objects.clear()
        for w in (self.position,self.start,self.end):
            w.setMaximum(len(p.clip.pts)-1 if p else 0)
        if p:
            self.start.setValue(p.start)
            self.end.setValue(p.end)
            for obj in p.objects:
                item = QListWidgetItem(obj.name)
                item.setCheckState(Qt.Checked if obj.visible else Qt.Unchecked)
                self.objects.addItem(item)
            self.objects.setCurrentRow(p.active)
            fx = p.current.effects
            self.invert.setChecked(fx.get("Invert",False))
            for key,w in self.controls.items():
                w.setValue(fx.get(key,CONTROLS[key][2]))
        self.syncing = False
        self.timeline_size()
        self.enable()
        self.refresh()

    def timeline_size(self):
        count = len(self.project.objects) if self.project else 1
        self.timeline.setMinimumSize((self.scroller.viewport().width()-2)*self.scale.value()
                                     if self.scale.value()>1 else 0,72+24*count)
        self.timeline.update()

    def refresh(self):
        p = self.project
        if self.syncing or self.closing:
            return
        self.timeline.update()
        if not p:
            self.clock.setText("00:00:00.000")
            return
        self.syncing = True
        self.position.setValue(p.index)
        self.syncing = False
        sec = p.clip.seconds(p.index)
        self.clock.setText(f"{int(sec//3600):02}:{int(sec//60)%60:02}:{sec%60:06.3f}")
        if self.render:
            self.pending = True
            return
        i = p.index
        view, tint = self.view.currentText(),self.tint.value()
        prompt = deepcopy(p.current.prompts.get(str(i),{}))
        objects = []
        for obj in p.objects:
            if obj.visible:
                keys = [str(j) for j in (i-1,i,i+1)]
                objects.append(Object(obj.name,True,{str(i):obj.prompts.get(str(i),{})},
                                      {k:obj.masks[k] for k in keys if k in obj.masks},obj.effects.copy()))
        self.render = True
        self.decoder.submit((p,i,objects,prompt,view,tint))

    def preview_failed(self,message):
        self.message(message)
        self.render_done()

    def display(self,data):
        p,i,rgb,prompt,compare = data
        if self.project is p and i == p.index:
            self.viewer.show_frame(rgb,prompt,compare)
            self.displayed = (id(p),i)
        self.render_done()

    def render_done(self):
        self.render = None
        if self.pending:
            self.pending = False
            self.refresh()

    def seek(self,i):
        if self.project and not self.syncing:
            p = self.project
            p.index = min(max(0,i),len(p.clip.pts)-1)
            self.refresh()

    def step(self,delta):
        if self.project:
            self.stop_play()
            self.seek(self.project.index+delta)

    def stop_play(self):
        self.timer.stop()
        self.play.setText("Play")

    def toggle(self):
        if self.timer.isActive():
            self.stop_play()
        elif self.project:
            if self.project.index >= self.project.end or self.project.index < self.project.start:
                self.seek(self.project.start)
            self.play.setText("Pause")
            self.timer.start(10)

    def tick(self):
        if self.closing:
            self.stop_play()
            return
        p = self.project
        if self.render:
            return
        if p.index >= p.end:
            self.stop_play()
        else:
            self.timer.setInterval(max(1,round(1000*(p.clip.seconds(p.index+1)-p.clip.seconds(p.index)))))
            self.seek(p.index+1)
            self.scroller.ensureVisible(int(104+p.index*self.timeline.scale()),40)

    def bound(self,first):
        if self.project:
            (self.start if first else self.end).setValue(self.project.index)

    def bounds(self):
        p = self.project
        if p and not self.syncing:
            self.syncing = True
            if self.start.value()>self.end.value():
                if self.sender()==self.start:
                    self.end.setValue(self.start.value())
                else:
                    self.start.setValue(self.end.value())
            p.start,p.end = self.start.value(),self.end.value()
            self.syncing = False
            self.dirty = True
            self.timeline.update()

    def entire(self):
        self.start.setValue(0)
        self.end.setValue(self.end.maximum())

    def select(self,index):
        if not self.syncing and self.project and index>=0 and not self.job:
            self.project.active = index
            self.syncing = True
            fx = self.project.current.effects
            self.invert.setChecked(fx.get("Invert",False))
            for key,w in self.controls.items():
                w.setValue(fx.get(key,CONTROLS[key][2]))
            self.syncing = False
            self.refresh()

    def visibility(self,item):
        if not self.syncing:
            self.project.objects[self.objects.row(item)].visible = item.checkState()==Qt.Checked
            self.dirty = True
            self.refresh()

    def rename(self):
        obj = self.project.current
        name,ok = QInputDialog.getText(self,"Rename subject","Name",text=obj.name)
        if ok and name.strip():
            obj.name = name.strip()
            self.dirty = True
            self.sync()

    def add_object(self):
        p = self.project
        p.active = len(p.objects)
        p.objects.append(Object(f"Subject {p.active+1}"))
        self.dirty = True
        self.sync()

    def delete_object(self):
        p = self.project
        if QMessageBox.question(self,"Delete","Remove this subject and track?")==QMessageBox.Yes:
            p.objects.pop(p.active)
            if not p.objects:
                p.objects.append(Object("Subject 1"))
            p.active = min(len(p.objects)-1,p.active)
            self.history.clear()
            self.future.clear()
            self.dirty = True
            self.sync()

    def clear_track(self):
        if QMessageBox.question(self,"Clear track","Remove this subject’s masks and prompts?")==QMessageBox.Yes:
            self.project.current.masks.clear()
            self.project.current.prompts.clear()
            self.history.clear()
            self.future.clear()
            self.dirty = True
            self.sync()

    def snapshot(self):
        p = self.project
        k = str(p.index)
        return p.active,p.index,deepcopy(p.current.prompts.get(k)),p.current.masks.get(k)

    def undo(self,redo):
        source,target = (self.future,self.history) if redo else (self.history,self.future)
        if not source or self.job:
            return
        p = self.project
        p.active,p.index,prompt,mask = source.pop()
        target.append(self.snapshot())
        for store,value in [(p.current.prompts,prompt),(p.current.masks,mask)]:
            key = str(p.index)
            if value is None:
                store.pop(key,None)
            else:
                store[key] = value
        self.dirty = True
        self.sync()

    def edit(self,kind,data):
        p = self.project
        if not p or self.job or self.closing:
            return
        self.stop_play()
        if getattr(self,"displayed",None)!=(id(p),p.index):
            self.message("Wait for the selected frame to load.")
            return
        obj,k = p.current,str(p.index)
        prompt = deepcopy(obj.prompts.get(k,{}))
        points = prompt.get("points",[])
        before = self.snapshot()
        if kind=="Point":
            if not data[2] and not (points or prompt.get("box")):
                if k not in obj.masks:
                    self.message("Start with Add or Box.")
                    return
                # Give a negative-only correction an interior anchor from the old prediction.
                dist = cv2.distanceTransform((get(p.cache,obj.masks[k])>127).astype(np.uint8),cv2.DIST_L2,3)
                cv2.circle(dist,tuple(data[:2]),15,0,-1)
                if dist.max()==0:
                    self.message("Use Add on the subject first.")
                    return
                points.append([*cv2.minMaxLoc(dist)[3],1])
            prompt["points"] = points+[data]
        elif kind=="Remove":
            if not points:
                return
            points.remove(min(points,key=lambda q:(q[0]-data[0])**2+(q[1]-data[1])**2))
            if not any(q[2] for q in points) and not prompt.get("box"):
                prompt = {}
        elif kind=="Box":
            prompt["box"] = data
        elif kind=="Stroke":
            if k not in obj.masks:
                self.message("Select the subject before brushing.")
                return
            prompt.setdefault("strokes",[]).append(data)
        elif kind=="Clear":
            prompt = {}
        if kind in ("Point","Remove","Box"):
            self.view.setCurrentText("Overlay")
        self.history = self.history[-99:]+[before]
        self.future.clear()
        self.dirty = True
        obj.visible = True
        if prompt:
            obj.prompts[k] = prompt
        else:
            obj.prompts.pop(k,None)
        if kind != "Stroke":
            obj.masks.pop(k,None)
        self.sync()
        if prompt and kind!="Stroke":
            self.propagate("frame")

    def effect(self,key,value):
        if not self.syncing and self.project:
            self.project.current.effects[key] = value
            self.dirty = True
            self.refresh()

    def reset_fx(self):
        obj = self.project.current
        obj.effects.clear()
        for key in list(obj.prompts):
            obj.prompts[key].pop("strokes",None)
            if not obj.prompts[key]:
                del obj.prompts[key]
        self.dirty = True
        self.sync()

    def propagate(self,direction):
        if self.job:
            return
        p = self.project
        snapshot = deepcopy(p)
        if direction!="frame":
            p.ranges.append([p.active,p.start,p.end,p.index,direction])
        self.last_draw = 0
        def work(job):
            def send(*args):
                job.update.emit(args)
            track(snapshot,self.engine,direction,job.control,send,job.status.emit)
            return f"{'Selection ready' if direction=='frame' else 'Tracking complete'}   ·   {snapshot.settings.model}   ·   {self.engine.device.upper()}"
        self.start_job("Running SAM 2.1…",work,self.message,self.tracked,direction!="frame")

    def tracked(self,data):
        i,key,n,total,seconds = data
        self.project.current.masks[str(i)] = key
        self.dirty = True
        self.progress.setRange(0,total)
        self.progress.setValue(n)
        self.message(f"{self.engine.device.upper()}   ·   {n} / {total} frames   ·   {n/seconds:.1f} fps   ·   {(total-n)*seconds/n:.0f}s remaining")
        if time.monotonic()-self.last_draw>.12 or n==total:
            self.last_draw = time.monotonic()
            self.seek(i)

    def configure(self):
        dialog = Preferences(self,self.settings)
        if dialog.exec():
            config = dialog.value()
            def prepare(job):
                checkpoint(config.model,download=True,check=job.control.check)
                job.control.check()
                return config
            self.start_job("Verifying model or downloading from Meta…",prepare,self.configured)

    def configured(self,config):
        self.settings = config
        if self.project:
            self.project.settings = config
            self.dirty = True
        self.monitor()
        self.message(f"SAM 2.1 {config.model}   ·   {config.size} px   ·   Ready")

    def deliver_masks(self):
        dialog = Delivery(self,self.project)
        if dialog.exec():
            opts = dialog.value()
            if not opts["directory"].strip():
                self.error("Choose an output folder.")
                return
            self.project.export = opts
            self.dirty = True
            self.write_export()

    def write_export(self):
        snapshot = deepcopy(self.project)
        def work(job):
            result = export(snapshot,job.control,lambda n,t:job.update.emit((n,t)))
            return f"Verified export   ·   {result}"
        self.start_job("Exporting…",work,self.message,self.exporting,True)

    def exporting(self,data):
        n,total = data
        self.progress.setRange(0,total)
        self.progress.setValue(n)
        self.message(f"Exporting and verifying   ·   {n} / {total}")
