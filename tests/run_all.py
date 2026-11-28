"""Lance les tests sans pytest : python tests/run_all.py"""
import importlib.util
import pathlib
import sys

spec = importlib.util.spec_from_file_location("t", pathlib.Path(__file__).parent / "test_recsys.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
failed = 0
for name in sorted(n for n in dir(module) if n.startswith("test_")):
    try:
        getattr(module, name)()
        print("OK  ", name)
    except Exception as exc:  # noqa: BLE001
        failed += 1
        print("FAIL", name, "->", repr(exc))
sys.exit(1 if failed else 0)
