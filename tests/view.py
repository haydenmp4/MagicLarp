import unittest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from app.viewer import Viewer
from tests.sample import sample


class ViewTest(unittest.TestCase):
    def test_clicks(self):
        app = QApplication.instance() or QApplication([])
        view = Viewer()
        view.resize(960, 640)
        view.show_frame(sample(0), {})
        view.show()
        app.processEvents()
        points = []
        view.edit.connect(lambda kind, point: points.append(point))
        for btn, x in [(Qt.LeftButton,210), (Qt.RightButton,740), (Qt.LeftButton,0)]:
            QTest.mouseClick(view, btn, pos=QPoint(x, 320) if x else QPoint(5,10))
        self.assertEqual(points, [[105,135,1], [370,135,0]])
        view.close()
