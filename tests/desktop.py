import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import torch
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPointF, QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtTest import QTest
from app.window import Window
from app.project import Project
from tests.media import generate


class EditorTest(unittest.TestCase):
    def test_editor(self):
        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        torch.set_num_threads(4)
        for name in ("segoeui","segoeuib","seguisym"):
            QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{name}.ttf")
        errors = []
        with (tempfile.TemporaryDirectory() as folder, patch("app.project.HOME", Path(folder)),
              patch("app.window.RECOVERY",Path(folder)/"auto.maskflow")):
            w = Window()
            w.error = errors.append
            w.show()
            def wait():
                deadline = time.monotonic()+90
                while w.job or w.render or w.strip_job:
                    app.processEvents()
                    time.sleep(.005)
                    self.assertLess(time.monotonic(),deadline)
                app.processEvents()
                self.assertFalse(errors,errors)
            video = generate(Path(folder)/"shot.mp4")
            w.import_video(video.path)
            wait()
            self.assertFalse(w.viewer.image.isNull())
            w.seek(5)
            wait()
            rect,s = w.viewer.rect_for_image()
            ticks = []
            timer = QTimer()
            timer.timeout.connect(lambda:ticks.append(1))
            timer.start(20)
            for x,btn in [(130,Qt.LeftButton),(370,Qt.RightButton)]:
                pos = (rect.topLeft()+QPointF(x*s,135*s)).toPoint()
                QTest.mouseClick(w.viewer,btn,pos=pos)
                wait()
            self.assertEqual(len(w.project.current.prompts["5"]["points"]),2)
            self.assertGreater(len(ticks),2)
            timer.stop()
            w.undo(False)
            self.assertEqual(len(w.project.current.prompts["5"]["points"]),1)
            w.undo(True)
            wait()
            w.propagate("both")
            wait()
            self.assertEqual(len(w.project.current.masks),12)
            w.seek(5)
            wait()
            if os.environ.get("MASKFLOW_SCREEN"):
                w.grab().save(os.environ["MASKFLOW_SCREEN"])
            w.project.export = dict(name="result",directory=folder,format="Matte ProRes MOV")
            w.write_export()
            wait()
            self.assertEqual(len(list(Path(folder,"result").glob("*.mov"))),1)
            w.path = Path(folder)/"test.maskflow"
            self.assertTrue(w.save_project())
            w.open_project(w.path)
            wait()
            self.assertEqual(w.project,Project.load(w.path))
            w.add_object()
            w.objects.setCurrentRow(0)
            w.objects.item(1).setCheckState(Qt.Unchecked)
            self.assertEqual(w.project.active,0)
            self.assertFalse(w.project.objects[1].visible)
            w.edit("Stroke",[0,4,[[130,135]]])
            w.reset_fx()
            w.backup()
            self.assertEqual(w.project,Project.load(Path(folder)/"auto.maskflow"))
            w.fullscreen()
            w.fullscreen()
            wait()
            w.dirty = False
            w.close()
            app.processEvents()
