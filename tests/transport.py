"""OpenFX pipe framing and shutdown tests. Never launch or automate Resolve."""
from io import BytesIO
import unittest
from unittest.mock import patch
import numpy as np
from app.ofx_worker import HEADER, INDEX, serve

POINTS = b"+500000500000"
def request(version=-3):
    return HEADER.pack(16,12,0,512,0,0,0,1,-2,len(POINTS),0,version)+POINTS


class Fragmented(BytesIO):
    def read(self,n):
        return super().read(min(n,7))


class TransportTests(unittest.TestCase):
    def test_guided_render_reuses_rgb_and_survives_cancelled_cache_hit(self):
        from app.ofx_worker import DEFAULTS
        options=list(DEFAULTS)
        options[5]=1
        payload=POINTS+b"|"+",".join(map(str,options)).encode()
        job=HEADER.pack(16,12,0,512,0,0,0,1,-4,len(payload),0,-150)+payload
        rgb=bytes(16*12*3)
        wire=job+b"D"+rgb+job+b"C"+job+b"D"+rgb
        result=BytesIO()
        with patch("app.ofx_worker.Tracker") as tracker:
            tracker.return_value.confidence={0:90}
            calls=iter([True,False,True])
            def predict(key,target,fetch):
                return fetch(target)[:,:,0] if next(calls) else np.zeros((12,16),np.uint8)
            tracker.return_value.predict.side_effect=predict
            serve(Fragmented(wire),result)
        ask=b"G"+INDEX.pack(0)
        matte=b"S"+bytes([90])+bytes(192)
        self.assertEqual(result.getvalue(),ask+matte+ask+ask+matte)

    def test_warm_hint_never_emits_a_frame(self):
        hint=HEADER.pack(0,0,0,4608,0,0,0,-37,0,0,0,0)
        wire=hint+request()+b"D"+bytes(16*12*3)
        with patch("app.ofx_worker.prepare_engine") as prepare, patch("app.ofx_worker.Tracker") as tracker:
            tracker.return_value.predict.side_effect=lambda key,target,fetch:fetch(0)[:,:,0]
            result=BytesIO()
            serve(Fragmented(wire),result)
            prepare.assert_called_once()
            self.assertEqual(prepare.call_args.args[2],4608)
            self.assertEqual(result.getvalue(),b"G"+INDEX.pack(0)+b"M"+bytes(192))

    def test_warm_hint_yields_to_real_jobs(self):
        from app.ofx_worker import Sessions,prepare_engine
        session=Sessions()
        with patch("app.ofx_worker.queued",return_value=True):
            prepare_engine(BytesIO(),session,4608)
        self.assertFalse(session.engines)
        node=session.acquire(7,4608)
        prepare_engine(BytesIO(),session,41984)
        self.assertIs(session.nodes[7],node)
        self.assertEqual(list(session.engines),[4608])
        session.close()

    def test_warm_hint_reuses_engine_and_survives_failure(self):
        from app.ofx_worker import Sessions,prepare_engine
        session=Sessions()
        with patch("app.ofx_worker.Engine.load") as load:
            prepare_engine(BytesIO(),session,4608)
            engine=session.engines[4608]
            self.assertIs(session.acquire(8,4608).engine,engine)
            self.assertEqual(load.call_count,1)
            session.close()
            load.side_effect=RuntimeError("startup failed")
            prepare_engine(BytesIO(),session,4608)
            self.assertFalse(session.engines)
            self.assertIsNot(session.acquire(9,4608).engine,engine)
        session.close()

    def test_split_reads_and_disconnects(self):
        job = request()+b"D"+bytes(16*12*3)
        with patch("app.ofx_worker.Tracker") as tracker:
            tracker.return_value.predict.side_effect=lambda key,target,fetch:fetch(0)[:,:,0]
            for size in [0,1,63,64,65,76,77,78,79,len(job)-1,len(job)]:
                result = BytesIO()
                serve(Fragmented(job[:size]),result)
                expected = b"G"+INDEX.pack(0) if size>=77 else b""
                if size==len(job):
                    expected += b"M"+bytes(16*12)
                self.assertEqual(result.getvalue(),expected)
            self.assertGreaterEqual(tracker.return_value.reset.call_count,11)

    def test_cancel_then_resume_and_legacy(self):
        with patch("app.ofx_worker.Tracker") as tracker:
            tracker.return_value.predict.side_effect=lambda key,target,fetch:fetch(0)[:,:,0]
            rgb = bytes(16*12*3)
            wire = (request()+b"C")*50+request()+b"D"+rgb+request(-1)+rgb
            result = BytesIO()
            serve(Fragmented(wire),result)
            self.assertEqual(result.getvalue(),(b"G"+INDEX.pack(0))*51+b"M"+bytes(192)
                             +b"F"+INDEX.pack(0)+b"M"+bytes(192))
