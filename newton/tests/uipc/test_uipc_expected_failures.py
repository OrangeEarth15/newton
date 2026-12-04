# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The lists of SolverUIPC's expected failures in Newton's multi-solver tests (``expected_failures.py``): every entry
names a module that applies the lists and a known cause, ``NEWTON_UIPC_TEST_OPTIONS`` selects the configuration's list,
and ``mark_expected_failures`` marks exactly the listed cases of a module, per device."""

import os
import re
import types
import unittest
from unittest import mock

from newton.tests.uipc import expected_failures as ef
from newton.tests.unittest_utils import patch_sys_module

_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # newton/tests


def _module_with_cases():
    """A test module of one class: ``test_a_uipc`` and ``test_b_uipc`` registered on two CUDA devices, ``test_c_uipc``
    skipped, and the method ``test_d_uipc``."""

    def case(self):
        pass

    names = [f"test_{x}_uipc_cuda_{d}" for x in "ab" for d in (0, 1)] + ["test_c_uipc", "test_d_uipc"]
    namespace = {name: types.FunctionType(case.__code__, {}, name) for name in names}  # a function each
    namespace["test_c_uipc"].__unittest_skip__ = True
    module = types.ModuleType("test_fake_solvers")
    module.TestFake = type("TestFake", (unittest.TestCase,), namespace)
    return module


class TestSolverUIPCExpectedFailures(unittest.TestCase):
    """Entries, configurations and the marking of SolverUIPC's expected failures in Newton's multi-solver tests."""

    def test_entries_name_modules_that_mark_them(self):
        """Name in every entry a test module of newton/tests/ that calls mark_expected_failures, and a known cause; a
        skip's reason is a sentence of its own, and no case is both expected to fail and skipped."""
        entries = [(c, case, cause) for c, cases in ef.EXPECTED_FAILURES.items() for case, cause in cases.items()]
        entries += [(c, case, None) for c, cases in ef.SKIPPED.items() for case in cases]
        for config, case, cause in entries:
            with self.subTest(config=config, case=case):
                module, cls, name = case.split(".", 2)
                self.assertTrue(
                    module.startswith("test_") and cls.startswith("Test") and "uipc" in (cls + name).lower()
                )
                if cause is None:
                    self.assertNotIn(case, ef.expected_failures(config))
                    self.assertTrue(ef.SKIPPED[config][case])
                else:
                    self.assertIn(cause, ef.CAUSES)
                with open(os.path.join(_TESTS, f"{module}.py"), encoding="utf-8") as f:
                    source = f.read()
                self.assertEqual(len(re.findall(r"^mark_expected_failures\(__name__\)$", source, re.M)), 1)
                self.assertRegex(source, rf"\b{cls}\b")
        self.assertIn("default", ef.EXPECTED_FAILURES)

    def test_configuration_of_the_variable(self):
        """Read the configuration from NEWTON_UIPC_TEST_OPTIONS, its items ordered by key, and its list.

        Unset or empty it is "default"; items are ordered by key, blanks dropped; an item without "=" is refused; a
        configuration without a list of its own takes the default's list.
        """
        for value, config in (
            (None, "default"),
            ("", "default"),
            ("integrator=bdf2", "integrator=bdf2"),
            (" integrator=bdf2 , contact_constitution=al-ipc ,", "contact_constitution=al-ipc,integrator=bdf2"),
        ):
            with self.subTest(value=value):
                env = {} if value is None else {ef.OPTIONS_VARIABLE: value}
                with mock.patch.dict(os.environ, env, clear=False):
                    if value is None:
                        os.environ.pop(ef.OPTIONS_VARIABLE, None)
                    self.assertEqual(ef.configuration(), config)
        with mock.patch.dict(os.environ, {ef.OPTIONS_VARIABLE: "integrator"}):
            with self.assertRaisesRegex(ValueError, "'integrator' is no key=value item"):
                ef.configuration()
        with mock.patch.dict(os.environ, {ef.OPTIONS_VARIABLE: "d_hat=0.001"}):
            self.assertIs(ef.expected_failures(), ef.EXPECTED_FAILURES["default"])
        for config in ef.EXPECTED_FAILURES:
            self.assertIs(ef.expected_failures(config), ef.EXPECTED_FAILURES[config])

    def test_marking(self):
        """Mark the listed cases of a module on every device, leave the others and the skipped ones alone.

        A case of the configuration's skips is skipped with its reason. A listed case the module lacks raises
        LookupError when there are CUDA test devices, and is passed over without them (its per-device registrations are
        then absent).
        """
        lists = {
            "default": {
                "test_fake_solvers.TestFake.test_a_uipc": "start",
                "test_fake_solvers.TestFake.test_c_uipc": "start",
            },
            "integrator=bdf2": {"test_fake_solvers.TestFake.test_d_uipc": "implicit-euler"},
        }
        skips = {"integrator=bdf2": {"test_fake_solvers.TestFake.test_b_uipc": "too slow"}}
        for config, marked, skipped in (
            ("", {"test_a_uipc_cuda_0", "test_a_uipc_cuda_1"}, set()),
            ("integrator=bdf2", {"test_d_uipc"}, {"test_b_uipc_cuda_0", "test_b_uipc_cuda_1"}),
        ):
            with self.subTest(config=config or "default"):
                module = _module_with_cases()
                with (
                    patch_sys_module(module.__name__, module),
                    mock.patch.dict(os.environ, {ef.OPTIONS_VARIABLE: config}),
                    mock.patch.object(ef, "EXPECTED_FAILURES", lists),
                    mock.patch.object(ef, "SKIPPED", skips),
                    mock.patch("newton.tests.unittest_utils.get_cuda_test_devices", return_value=["cuda:0"]),
                ):
                    ef.mark_expected_failures(module.__name__)
                functions = vars(module.TestFake)
                got = {name for name, func in functions.items() if getattr(func, "__unittest_expecting_failure__", 0)}
                self.assertEqual(got, marked)
                got = {
                    name for name, func in functions.items() if name != "test_c_uipc" and hasattr(func, "__wrapped__")
                }
                self.assertEqual(got, skipped)
                for name in skipped:
                    with self.assertRaisesRegex(unittest.SkipTest, "under integrator=bdf2: too slow"):
                        functions[name](None)
        module = _module_with_cases()
        missing = {"default": {"test_fake_solvers.TestFake.test_e_uipc": "start"}}
        with (
            patch_sys_module(module.__name__, module),
            mock.patch.dict(os.environ, {ef.OPTIONS_VARIABLE: ""}),
            mock.patch.object(ef, "EXPECTED_FAILURES", missing),
        ):
            with mock.patch("newton.tests.unittest_utils.get_cuda_test_devices", return_value=["cuda:0"]):
                with self.assertRaisesRegex(
                    LookupError, "test_fake_solvers has no SolverUIPC case TestFake.test_e_uipc"
                ):
                    ef.mark_expected_failures(module.__name__)
            with mock.patch("newton.tests.unittest_utils.get_cuda_test_devices", return_value=[]):
                ef.mark_expected_failures(module.__name__)

    def test_inherited_expected_failure_does_not_leak_to_siblings(self):
        """Marking an inherited UIPC test as expectedFailure must not mark the base class or sibling solver classes."""

        class Base(unittest.TestCase):
            def test_shared(self):
                self.fail("boom")

        class TestUIPC(Base):
            pass

        class TestOther(Base):
            pass

        module = types.ModuleType("test_fake_inherit")
        module.Base = Base
        module.TestUIPC = TestUIPC
        module.TestOther = TestOther
        lists = {"default": {"test_fake_inherit.TestUIPC.test_shared": "start"}}
        with (
            patch_sys_module(module.__name__, module),
            mock.patch.dict(os.environ, {ef.OPTIONS_VARIABLE: ""}),
            mock.patch.object(ef, "EXPECTED_FAILURES", lists),
            mock.patch.object(ef, "SKIPPED", {}),
            mock.patch("newton.tests.unittest_utils.get_cuda_test_devices", return_value=["cuda:0"]),
        ):
            ef.mark_expected_failures(module.__name__)

        self.assertTrue(getattr(TestUIPC.test_shared, "__unittest_expecting_failure__", False))
        self.assertFalse(getattr(Base.test_shared, "__unittest_expecting_failure__", False))
        self.assertFalse(getattr(TestOther.test_shared, "__unittest_expecting_failure__", False))

        # Run both subclasses in the same process: UIPC fails as expectedFailure, sibling fails as failure
        suite_uipc = unittest.TestSuite([TestUIPC("test_shared")])
        res_uipc = unittest.TestResult()
        suite_uipc.run(res_uipc)
        self.assertEqual(len(res_uipc.expectedFailures), 1)
        self.assertEqual(len(res_uipc.failures), 0)

        suite_other = unittest.TestSuite([TestOther("test_shared")])
        res_other = unittest.TestResult()
        suite_other.run(res_other)
        self.assertEqual(len(res_other.expectedFailures), 0)
        self.assertEqual(len(res_other.failures), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
