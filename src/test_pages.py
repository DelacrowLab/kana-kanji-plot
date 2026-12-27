"""Check the public bundle separately from the offline font picker."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PagesBuildTest(unittest.TestCase):
    def test_public_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'dist'
            subprocess.run([sys.executable, str(ROOT/'src/build.py'), '--pages', str(out)],
                           check=True)
            self.assertEqual({p.name for p in out.iterdir()},
                             {'index.html', '_headers', 'OFL-Noto-Sans-JP.txt'})
            self.assertEqual((out/'_headers').read_text().splitlines(),
                             ['/*', '  X-Robots-Tag: noindex, nofollow'])
            page = (out/'index.html').read_text(encoding='utf-8')
            self.assertIn('<meta name="robots" content="noindex, nofollow">', page)
            for token in ('游ゴシック', 'ヒラギノ', 'font-plots/', 'font-picker',
                          'registerFontPlot', 'data:font/woff', 'Yu Gothic', 'Hiragino'):
                self.assertFalse(token in page, token)
            data = json.loads(page.split('id="glyph-data">')[1].split('</script>')[0])
            self.assertEqual(data['font']['family'], 'Noto Sans JP')
            self.assertEqual(len(data['glyphs']), 6540)
            self.assertLess((out/'index.html').stat().st_size, 25 * 1024 * 1024)

    def test_unrelated_files_are_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'private.txt').write_text('local')
            result = subprocess.run([sys.executable, str(ROOT/'src/build.py'), '--pages', tmp],
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'unexpected', result.stderr)
