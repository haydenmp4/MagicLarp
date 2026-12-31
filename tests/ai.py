from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from app.project import Project, Object, get
from app.tracking import track, Control, Cancelled
from app.segmentation import Engine, Settings
from tests.media import generate
from tests.sample import sample


class TrackingTest(unittest.TestCase):
    def test_workflow(self):
        torch.set_num_threads(4)
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp, patch("app.project.HOME",Path(tmp)):
            project = Project(generate(Path(tmp)/"shot.mp4"), index=6)
            project.current.prompts["6"] = {"points": [[135,135,1], [370,135,0]]}
            def run(direction, control=None):
                def accept(i, token, n, total, t):
                    project.current.masks[str(i)] = token
                track(project, engine, direction, control or Control(), accept, print, chunk=4)

            run("frame")
            self.assertEqual(len(project.current.masks), 1)
            run("both")
            self.assertEqual(len(project.current.masks), 12)
            for i in range(12):
                m = get(project.cache, project.current.masks[str(i)])
                self.assertEqual(m.shape, (270,480))
                self.assertGreater(m[135,105+i*5], 127)
                self.assertLess(m[135,370], 128)
            project.current.prompts["8"] = {"box": [310,72,430,196]}
            run("forward")
            self.assertGreater(get(project.cache, project.current.masks["10"])[135,370],127)
            project.objects.append(Object("Second"))
            project.active = 1
            project.current.prompts["6"] = {"points": [[370,135,1]]}
            run("both")
            self.assertGreater(get(project.cache, project.current.masks["1"])[135,370],127)
            self.assertLess(get(project.cache, project.objects[0].masks["1"])[135,370],127)
            path = Path(tmp)/"work.maskflow"
            project.save(path)
            self.assertEqual(project, Project.load(path))
            control = Control()
            control.stop.set()
            with self.assertRaises(Cancelled):
                run("both", control)
            engine.device = "cuda"  # simulate dispatch even on CPU-only machines
            with self.assertLogs(level="ERROR"):
                self.assertTrue(engine.run(Settings(), self.simulate_oom, print))
            _, mask = next(engine.predict(Settings(size=512, cpu=True), sample, (480,270),
                                          range(1), {"points":[[105,135,1]]}))
            self.assertGreater(mask[135,105],127)

    def simulate_oom(self, config):
        if not config.cpu:
            raise torch.cuda.OutOfMemoryError("simulated")
        return config.cpu

