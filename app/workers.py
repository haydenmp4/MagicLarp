import logging
from PySide6.QtCore import QThread, Signal
from app.tracking import Control, Cancelled


class Job(QThread):
    status = Signal(str)
    update = Signal(object)
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, function):
        super().__init__()
        self.function = function
        self.control = Control()

    def run(self):
        try:
            result = self.function(self)
            self.result.emit(result)
        except Cancelled:
            self.status.emit("Stopped   ·   Completed masks kept")
        except Exception as exc:
            logging.exception("Operation failed")
            self.failed.emit(str(exc) or type(exc).__name__)
