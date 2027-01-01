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

    def test_window_raw_size_boundary(self):
        for v in ("window:1073741824", "window:1048576k"):
            with self.subTest(v=v):
                self.assertEqual(plan.kv_host_setting(env(v)), ("window", 1 << 30))
                self.assertEqual(plan.kv_host_pinned_mib(CTX, environ=env(v)), 0)
        with self.assertRaisesRegex(ValueError, "bad window size"):
            plan.kv_host_setting(env("window:2147483648"))


class KvHostVramTest(unittest.TestCase):
    def test_saved_and_pinned_mib(self):
        self.assertEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("off")), 0.0)
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("all")), 1020.0, places=3)
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("window:32k")), 848.75, places=3)
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, environ=env("window")), 677.5, places=3)
        self.assertAlmostEqual(plan.kv_host_pinned_mib(CTX, environ=env("window:32k")), 1020.0, places=3)

    def test_the_mtp_layer_pins_its_kv_too(self):
        mtp = {"YSKN_Q4_MTP": "mtp.yskn"}
        self.assertAlmostEqual(plan.kv_host_pinned_mib(CTX, environ=dict(env("all"), **mtp)), 1122.0, places=3)
        self.assertAlmostEqual(plan.kv_host_pinned_mib(CTX, environ=dict(env("window:32k"), **mtp)), 1122.0, places=3)
        self.assertEqual(plan.kv_host_pinned_mib(CTX, environ=dict(env("off"), **mtp)), 0.0)
        self.assertEqual(plan.kv_host_pinned_mib(CTX, environ=dict(env("window:262144"), **mtp)), 0.0)

    def test_window_covering_the_context_is_off(self):
        e = env("window:262144")
        self.assertEqual(plan.kv_host_saved_vram_mib(CTX, environ=e), 0.0)
        self.assertEqual(plan.kv_host_pinned_mib(CTX, environ=e), 0.0)

    def test_loop_passes_add_qsa_layers(self):
        # 10 QSA layers + 4 per extra loop pass
        self.assertAlmostEqual(plan.kv_host_saved_vram_mib(CTX, loop_passes=2, environ=env("all")), 1428.0, places=3)


class KvHostPlanEnvironTest(unittest.TestCase):
    ARGS = dict(vram_total_mib=24576, vram_free_mib=23000, ram_total_mib=65536, ram_avail_mib=50000,
                max_ctx=CTX, host_expert_layers="off")

    def plan_notes(self, process_env, supplied_env):
        from unittest.mock import patch
        with patch.dict("os.environ", process_env):
            return plan.plan_qwen4(**self.ARGS, environ=supplied_env).notes

    def test_plan_honors_supplied_environ(self):
        notes = self.plan_notes(env("off"), env("all"))
        self.assertTrue(any("1020 MiB of VRAM saved" in n for n in notes), notes)
        notes = self.plan_notes(env("all"), env("off"))
        self.assertFalse(any(n.startswith("KV host") for n in notes), notes)

    def test_low_host_ram_is_refused_without_host_expert_layers(self):
        low = dict(self.ARGS, ram_avail_mib=3000)
        with self.assertRaisesRegex(plan.Qwen4PlanError, "MiB of pinned host RAM, 3000.0 available"):
            plan.plan_qwen4(**low, environ=env("all"))
        plan.plan_qwen4(**low, environ=env("off"))

    def test_low_host_ram_is_refused_when_the_environment_fixes_the_layers(self):
        low = dict(self.ARGS, ram_avail_mib=3000)
        with self.assertRaisesRegex(plan.Qwen4PlanError, "MiB of pinned host RAM, 3000.0 available"):
            plan.plan_qwen4(**low, environ={**env("all"), "YSKN_Q4_HOST_EXPERT_LAYERS": "4"})

    def test_host_ram_counts_the_kv_only_with_rotg4_when_the_planner_places_experts(self):
        from unittest.mock import patch
        # 4 layers of 100 MiB fit in 3000 MiB of host RAM (plus the 2048 MiB reserve); 1020 MiB of KV on top do not.
        args = dict(self.ARGS, ram_avail_mib=3000, ple_mode="mmap", os_name="posix", host_expert_layers=4,
                    expert_cache="off", weights_path="unused.yq4", environ=env("all"))
        with patch.object(plan, "_host_expert_layer_bytes", return_value=[100 * plan.MIB] * 40):
            result = plan.plan_qwen4(**args, kv_mode="bf16")  # what the CLI passes for YSKN_Q4_KV_MODE=bf16
            self.assertFalse(any(n.startswith("KV host") for n in result.notes), result.notes)
            with self.assertRaisesRegex(plan.Qwen4PlanError, "needs 1420.0 MiB of pinned host RAM"):
                plan.plan_qwen4(**args, kv_mode="rotg4")

    def test_window_covering_the_context_has_no_note(self):
        notes = self.plan_notes(env("off"), env("window:256K"))
        self.assertFalse(any(n.startswith("KV host") for n in notes), notes)

    def test_window_note(self):
        notes = self.plan_notes(env("off"), env("window:32k"))
        self.assertIn("KV host: RotG4 KV codes in pinned host RAM (1020 MiB), last 32768 positions also in VRAM, "
                      "849 MiB of VRAM saved", notes)


class KvHostFitTest(unittest.TestCase):
    SMALL = dict(vram_total_mib=12288, vram_free_mib=11650, ram_total_mib=65536, ram_avail_mib=50000,
                 ple_mode="mmap", os_name="posix")

    def test_a_context_that_fits_only_with_host_kv_is_accepted(self):
        for extra in (dict(profile="P4"), {}, dict(max_ctx=8192), dict(weights_bytes=int(plan.PROFILES["P4"].weights_mib * plan.MIB))):
            with self.subTest(extra=extra):
                self.assertEqual(plan.plan_qwen4(**self.SMALL, **extra, environ=env("all")).max_ctx, 8192)
        with self.assertRaises(plan.Qwen4PlanError):
            plan.plan_qwen4(**self.SMALL, profile="P4", environ=env("off"))

    def test_a_context_that_fits_without_host_kv_does_not_change(self):
        args = dict(self.SMALL, vram_total_mib=24576, vram_free_mib=20000)
        off, on = (plan.plan_qwen4(**args, environ=env(v)) for v in ("off", "all"))
        self.assertEqual((off.profile, off.max_ctx), (on.profile, on.max_ctx))

    def test_host_ram_is_checked_at_the_context_limit_of_the_model(self):
        args = dict(vram_total_mib=24576, vram_free_mib=23000, ram_total_mib=65536, ram_avail_mib=5000,
                    profile="P4", ple_mode="mmap", os_name="posix", _host_expert_ctx_cap=32768)
        for value in ("all", "window:64K"):
            with self.subTest(value=value):
                result = plan.plan_qwen4(**args, environ=env(value))
                self.assertEqual(result.max_ctx, 32768)
                self.assertEqual(any(n.startswith("KV host") for n in result.notes), value == "all")


if __name__ == "__main__":
    unittest.main()
