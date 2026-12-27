"""Public and offline builds must never exchange font resources."""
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
            for token in ('id="font-picker"', 'Noto Sans JP Regular', 'ヒラギノ角ゴ ProN W3',
                          'type="file"', "connect-src 'none'"):
                self.assertTrue(token in page, token)
            for token in ('font-plots/', 'registerFontPlot', 'data:font/', 'data:application/font',
                          '游ゴシック', 'Yu Gothic', 'YuGothic', 'device-yu',
                          'base64,d09G', 'base64,dHRj', '/*web*/', '__DEVICE_'):
                self.assertFalse(token in page, token)
            data = json.loads(page.split('id="glyph-data">')[1].split('</script>')[0])
            self.assertEqual(data['font']['family'], 'Noto Sans JP')
            self.assertEqual(len(data['glyphs']), 6540)
            for key in ('yu', 'hira'):
                table = json.loads((ROOT/'sources'/f'device-{key}.json').read_text(encoding='utf-8'))
                if key == 'hira':
                    published = json.loads(page.split('id="device-hira">')[1].split('</script>')[0])
                    self.assertTrue(table == published, 'Published Hiragino table differs from source')
                self.assertEqual(set(table), set(data['glyphs']))
                for ch, record in table.items():
                    dx, dy, radius, area, strokes = record
                    self.assertTrue(all(type(x) in (int, float) for x in (dx, dy, radius, area)))
                    self.assertTrue(0 < radius <= 4 and 0 < area < 240**2)
                    self.assertEqual(len(strokes), len(data['glyphs'][ch]['strokes']), ch)
                    for stroke in strokes:
                        self.assertEqual(len(stroke), 4)
                        self.assertTrue(all(type(x) in (int, float) and 0 <= x <= 240 for x in stroke))
                expected = {'yu': [54, 91.1, 185.3, 91.1], 'hira': [53.04, 84.06, 187.63, 84.06]}
                self.assertEqual(table['木'][4][0], expected[key])
            self.assertLess((out/'index.html').stat().st_size, 25 * 1024 * 1024)

    def test_offline_keeps_local_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'offline.html'
            subprocess.run([sys.executable, str(ROOT/'src/build.py'), '--output', str(out)], check=True)
            html = out.read_text(encoding='utf-8')
            self.assertTrue('window.registerFontPlot' in html and 'font-plots/' in html)
            for face in ('游ゴシック Regular', 'ヒラギノ角ゴ ProN W3'):
                self.assertTrue(face in html, face)
            self.assertFalse('id="device-yu"' in html or '/*web*/' in html or '__DEVICE_' in html)

    def test_unrelated_files_are_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'private.txt').write_text('local')
            result = subprocess.run([sys.executable, str(ROOT/'src/build.py'), '--pages', tmp],
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'unexpected', result.stderr)
