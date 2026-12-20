"""YSKN_Q4_KV_HOST planner math: same parsing as the engine (engine_qwen4.cpp) and the VRAM it saves."""

import unittest

from yasakani import qwen4_gpu_plan as plan

CTX = 196608


def env(value):
    return {"YSKN_Q4_KV_HOST": value}


class KvHostSettingTest(unittest.TestCase):
    def test_off_values(self):
        for v in ("", "0", "off"):
            with self.subTest(v=v):
                self.assertEqual(plan.kv_host_setting(env(v)), ("off", 0))
        self.assertEqual(plan.kv_host_setting({}), ("off", 0))

    def test_all_values(self):
        for v in ("1", "all"):
            with self.subTest(v=v):
                self.assertEqual(plan.kv_host_setting(env(v)), ("all", 0))

    def test_window_values(self):
        self.assertEqual(plan.kv_host_setting(env("window")), ("window", 65536))
        self.assertEqual(plan.kv_host_setting(env("window:32k")), ("window", 32768))
        self.assertEqual(plan.kv_host_setting(env("window:32K")), ("window", 32768))
        self.assertEqual(plan.kv_host_setting(env("window:1024")), ("window", 1024))

    def test_rejects_what_the_engine_rejects(self):
        for v in ("window:", "windowx", "window:3000", "window:512", "window:32m", "window:abc", "host", "2",
                  "off ", " all", "window:+1024", "window: 1024", "window:\uff11\uff10\uff12\uff14",
                  "window:1073741825", "window:99999999999k"):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    plan.kv_host_setting(env(v))


class KvHostVramTest(unittest.TestCase):
    def test_saved_and_pinned_mib(self):
        self.assertEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("off")), 0.0)
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("all")), 1020.0, places=3)
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("window:32k")), 848.75, places=3)
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("window")), 677.5, places=3)
        self.assertAlmostEqual(plan.kv_host_pinned_mib(CTX, environ=env("window:32k")), 1020.0, places=3)

    def test_window_covering_the_context_is_off(self):
        e = env("window:262144")
        self.assertEqual(plan.kv_host_saved_vram_mib(CTX, environ=e), 0.0)
        self.assertEqual(plan.kv_host_pinned_mib(CTX, environ=e), 0.0)

    def test_loop_passes_add_qsa_layers(self):
        # 10 QSA layers + 4 per extra loop pass
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, loop_passes=2, environ=env("all")), 1428.0, places=3)


if __name__ == "__main__":
    unittest.main()
