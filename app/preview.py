"""A single decoder per preview session with one pending render at most."""
from threading import Condition
import logging
from PySide6.QtCore import QThread, Signal
from app.video import Reader
from app.refinement import combine, preview


class PreviewThread(QThread):
    ready = Signal(object)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.lock = Condition()
        self.request = None
        self.stopping = False

    def submit(self, request):
        with self.lock:
            self.request = request
            self.lock.notify()

    def stop(self):
        with self.lock:
            self.stopping = True
            self.lock.notify()

    def run(self):
        reader = None
        try:
            while True:
                with self.lock:
                    self.lock.wait_for(lambda: self.request is not None or self.stopping)
                    if self.stopping:
                        return
                    project,index,objects,prompt,view,tint = self.request
                    self.request = None
                try:
                    if not reader or reader.clip is not project.clip:
                        if reader and reader.source:
                            reader.source.close()
                        reader = Reader(project.clip)
                    rgb = reader.read(index)
                    if view!="Original":
                        mask = combine(project.cache,objects,index,rgb.shape[:2],rgb)
                        rgb = preview(rgb,mask,view,tint)
                    self.ready.emit((project,index,rgb,prompt,view=="Compare"))
                except Exception as exc:
                    logging.exception("Preview failed")
                    self.failed.emit(str(exc))
                    if reader and reader.source:
                        reader.source.close()
                    reader = None
        finally:
            if reader and reader.source:
                reader.source.close()
