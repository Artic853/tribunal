import json
import tempfile
import unittest
from pathlib import Path
from tribunal.audit import AuditLog, verify


class RecoveryTests(unittest.TestCase):
    def test_bad_records_do_not_get_extended(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            log = AuditLog(str(path))
            log.append({"event": "sample"})
            original = path.read_bytes()
            for damaged in [b"{", b"{}\n", b"[]\n", b"\xff\n"]:
                path.write_bytes(original + damaged)
                self.assertEqual(verify(str(path))[:2], (False, 1))
                with self.assertRaises(ValueError):
                    AuditLog(str(path))
                self.assertEqual(path.read_bytes(), original + damaged)

    def test_restart_checks_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            log = AuditLog(str(path))
            for i in range(4):
                log.append({"row": i})
            self.assertEqual(len(AuditLog(str(path))), 4)
            lines = path.read_bytes().splitlines(keepends=True)
            rec = json.loads(lines[1])
            rec["payload"]["row"] = 88
            lines[1] = json.dumps(rec).encode() + b"\n"
            path.write_bytes(b"".join(lines))
            with self.assertRaises(ValueError):
                AuditLog(str(path))
            self.assertEqual(verify(str(path))[:2], (False, 1))
