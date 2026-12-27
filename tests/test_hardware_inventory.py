import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import hardware_inventory as hi


class HardwareInventoryTest(unittest.TestCase):
    def test_parse_nvidia_csv(self):
        rows = hi.parse_nvidia_csv('NVIDIA GeForce RTX 5080, 16376 MiB, 954 MiB, 2805 MHz, 360.00 W\n')
        self.assertEqual(len(rows), 1)
        self.assertIn("16376 MiB", rows[0]["raw_fields"])

    def test_collect_inventory_shape_cross_platform(self):
        inv = hi.collect_inventory()
        self.assertEqual(inv["schema"], "hardware-inventory-v1")
        self.assertTrue(inv["drives"])

    def test_ram_and_cpu_returncode_failure_not_recorded_as_zero(self):
        fake_windll = mock.MagicMock()
        fake_windll.kernel32.GlobalMemoryStatusEx.return_value = 0
        with mock.patch.object(hi.os, "name", "nt"), mock.patch.object(hi.ctypes, "windll", fake_windll, create=True):
            self.assertEqual(hi._ram_gb(), (None, None))
        fake_proc = mock.MagicMock(returncode=1, stdout="16\n", stderr="err")
        with mock.patch.object(hi.os, "name", "nt"), mock.patch("subprocess.run", return_value=fake_proc):
            self.assertIsNone(hi._physical_cores())

    def test_posix_physical_cpu_and_unknown_avail_ram_not_zero(self):
        # POSIX physical cores from lscpu: 4 cores/socket * 2 sockets = 8 physical (not logical count if 16)
        fake_lscpu = mock.MagicMock(returncode=0, stdout="Core(s) per socket: 4\nSocket(s): 2\n")
        with mock.patch.object(hi.os, "name", "posix"), mock.patch("subprocess.run", return_value=fake_lscpu):
            self.assertEqual(hi._physical_cores(), 8)
        # sysconf avail sentinel -1 -> avail None (never 0.0)
        def fake_sysconf(key):
            if key == "SC_PHYS_PAGES":
                return 1000000
            if key == "SC_PAGE_SIZE":
                return 4096
            return -1
        with mock.patch.object(hi.os, "name", "posix"), mock.patch.object(hi.os, "sysconf", side_effect=fake_sysconf, create=True):
            tot, av = hi._ram_gb()
        self.assertIsNotNone(tot)
        self.assertIsNone(av, "unknown avail pages -1 must be None, not 0.0")

    def test_enumerates_all_windows_drives_and_posix_mounts(self):
        with mock.patch.object(hi.os, "name", "nt"), \
                mock.patch.object(hi, "_windows_drive_roots", return_value=["C:\\", "D:\\", "E:\\"]), \
                mock.patch("os.path.exists", side_effect=lambda p: p in ("C:\\", "D:\\")):
            self.assertEqual(hi._drive_roots(), ["C:\\", "D:\\"])
        sample_mounts = "proc /proc proc rw 0 0\n/dev/sda1 / ext4 rw 0 0\n/dev/sdb1 /mnt/data ext4 rw 0 0\n"
        self.assertIn("/mnt/data", hi._parse_proc_mounts(sample_mounts))

    def test_atomic_write_cleans_temp_and_main_gpu_count_truthful(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            d = Path(tmp.name)
            target = d / "hw.json"
            with mock.patch("os.replace", side_effect=OSError("denied")):
                with self.assertRaises(OSError):
                    hi._atomic_write(target, b"{}")
            self.assertFalse(list(d.glob("hw.json.*")))
            inv = hi.collect_inventory()
            inv["gpu_query"] = [{"error": "no nvidia-smi"}]
            with mock.patch.object(hi, "collect_inventory", return_value=inv):
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = hi.main(["--out", str(d / "out.json")])
                self.assertEqual(rc, 0)
                self.assertIn("gpus=0", buf.getvalue())
        finally:
            tmp.cleanup()


    def test_proc_mounts_unescapes_all_octal_escapes_without_double_decoding(self):
        raw = "x /mnt/sp\\040ace ext4 rw 0 0\nx /mnt/tab\\011name ext4 rw 0 0\nx /mnt/nl\\012line ext4 rw 0 0\nx /mnt/bs\\134path ext4 rw 0 0\nx /mnt/lit\\134040 ext4 rw 0 0\n"
        got = hi._parse_proc_mounts(raw)
        self.assertIn("/mnt/sp ace", got)
        self.assertIn("/mnt/tab\tname", got)
        self.assertIn("/mnt/nl\nline", got)
        self.assertIn("/mnt/bs\\path", got)
        self.assertIn("/mnt/lit\\040", got)
        self.assertNotIn("/mnt/lit ", got)

    def test_posix_unsupported_avail_pages_keeps_total_ram(self):
        def fake_sysconf(key):
            if key == "SC_PHYS_PAGES":
                return 1000000
            if key == "SC_PAGE_SIZE":
                return 4096
            raise ValueError("SC_AVPHYS_PAGES unsupported")
        with mock.patch.object(hi.os, "name", "posix"), mock.patch.object(hi.os, "sysconf", side_effect=fake_sysconf, create=True):
            tot, av = hi._ram_gb()
        self.assertIsNotNone(tot, "obtainable total RAM must survive avail-pages sysconf ValueError")
        self.assertIsNone(av)


if __name__ == "__main__":
    unittest.main()
