from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path


FRONTEND_FOREST_DIR = Path(__file__).resolve().parents[1] / "frontend" / "forest"
STATE_IMPORT_RE = re.compile(r'from\s+["\'](\./state\.js\?v=[^"\']+)["\']')


class FrontendModuleGraphTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is required for frontend behavior checks")
    def test_readiness_icons_leave_loading_state(self) -> None:
        result = subprocess.run(
            [shutil.which("node"), "--experimental-vm-modules",
             str(Path(__file__).with_name("user_readiness_icons.mjs"))],
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_forest_modules_share_one_state_module_url(self) -> None:
        imports: list[tuple[str, str]] = []
        for module_path in sorted(FRONTEND_FOREST_DIR.glob("*.js")):
            source = module_path.read_text(encoding="utf-8")
            imports.extend(
                (module_path.name, match.group(1))
                for match in STATE_IMPORT_RE.finditer(source)
            )

        self.assertGreaterEqual(
            len(imports),
            2,
            "Expected multiple forest modules to import shared state",
        )
        import_urls = {import_url for _, import_url in imports}
        self.assertEqual(
            len(import_urls),
            1,
            "Forest modules must use the exact same state.js URL so the browser "
            f"keeps one forestState singleton; found: {imports}",
        )


if __name__ == "__main__":
    unittest.main()
