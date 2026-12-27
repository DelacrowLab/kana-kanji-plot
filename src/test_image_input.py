"""End-to-end raster input tests with independent, hand-drawn stroke geometry."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from plot_font import main


class RasterTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / 'in.png'
        canvas = Image.new('RGB', (269, 260), '#e4e4e4')
        draw = ImageDraw.Draw(canvas)
        # Two disconnected strokes per character. Just one blank column.
        for x in (8, 135):
            draw.rectangle((x + 14, 25, x + 111, 40), fill='black')
            draw.rectangle((x, 102, x + 125, 117), fill='black')
        draw.rectangle((46, 157, 186, 179), fill='black')
        canvas.save(self.source)
        self.text = '二二\n一'

    def invoke(self, filename, *args, text=None):
        path = self.folder / filename
        argv = ['plot_font.py', '--image', str(self.source), '--text',
                self.text if text is None else text, '--output', str(path), *args]
        with patch('sys.argv', argv):
            main()
        return path

    def test_positions(self):
        data = json.loads(self.invoke('positions.json').read_text())
        self.assertEqual(data['size'], [269, 260])
        glyphs = data['characters']
        self.assertEqual([g['character'] for g in glyphs], list('二二一'))
        for x, g in zip((8, 135), glyphs):
            top, bottom = g['strokes']
            for row, y, lo, hi in [(top, 33, x + 14, x + 112), (bottom, 110, x, x + 126)]:
                self.assertAlmostEqual(row[1], y, delta=1.5)
                self.assertAlmostEqual(row[3], y, delta=1.5)
                self.assertTrue(lo < row[0] < lo + 9)
                self.assertTrue(hi - 9 < row[2] < hi)
        start, y, end, v = glyphs[2]['strokes'][0]
        self.assertLess(start, 55)
        self.assertGreater(end, 178)
        self.assertAlmostEqual(y, 168.5, delta=1.5)
        self.assertAlmostEqual(v, y, delta=1)

    def test_overlay_and_layer(self):
        def pixels(file):
            with Image.open(file) as im:
                return np.asarray(im.convert('RGBA'))
        original = pixels(self.source)
        overlay = pixels(self.invoke('overlay.png'))
        layer = pixels(self.invoke('layer.png', '--background', 'transparent',
                                   '--glyph-opacity', '0'))
        self.assertEqual(overlay.shape, original.shape)
        changed = (original != overlay).any(axis=2)
        self.assertTrue(changed.any())
        self.assertTrue(np.array_equal(changed, layer[:, :, 3] > 0))
        self.assertFalse(original[changed, 0].any())
        self.assertTrue((layer[layer[:, :, 3] == 255, :3] == [224, 24, 35]).all())
        self.assertGreater(layer[:, :, 3].max(), 0)
        self.assertTrue(np.array_equal(pixels(self.source), original))

    def test_mismatch_empty_and_overwrite(self):
        before = self.source.read_bytes()
        for text in ('二二', '二二二\n一', '二二\n', 'A', '二\n一'):
            with self.subTest(text=text), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.invoke('invalid.png', text=text)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke('in.png')
        self.assertFalse((self.folder / 'invalid.png').exists())
        self.assertEqual(before, self.source.read_bytes())
        Image.new('RGB', (100, 100), 'white').save(self.source)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke('blank.png', text='一')
        self.assertFalse((self.folder / 'blank.png').exists())

    def test_three_weights_and_repeated_vertical_components(self):
        from PIL import ImageFont
        from image_plot import map_text
        from catalog_data import HERE
        font = ImageFont.truetype(str(HERE.parent / 'assets/NotoSansJP-VF.ttf'), 196)
        for weight in (400, 700, 900):
            with self.subTest(weight=weight):
                font.set_variation_by_axes([weight])
                canvas = Image.new('RGBA', (710, 260), '#e4e4e4')
                draw = ImageDraw.Draw(canvas)
                for i, char in enumerate('二川書'):
                    draw.text((10 + i*230, 0), char, font=font, fill='black')
                data = map_text(canvas, '二川書')
                self.assertEqual([len(g['strokes']) for g in data['characters']], [2, 3, 10])
                for i, glyph in enumerate(data['characters']):
                    x, y, u, v = glyph['box']
                    self.assertTrue(i*230 <= x < u <= (i+1)*230)
                    points = np.asarray(glyph['strokes']).reshape(-1, 2)
                    angles = np.arange(128) * np.pi/64
                    circle = np.column_stack((np.cos(angles), np.sin(angles)))
                    samples = (points[:, None, :] + glyph['radius'] * circle).astype(int)
                    self.assertTrue((np.asarray(canvas)[samples[..., 1], samples[..., 0], 0] < 128).all())
                verticals = np.asarray(data['characters'][1]['strokes'])
                self.assertTrue(np.all(np.diff(verticals[:, 0]) > 20))
                self.assertTrue(np.all(verticals[:, 3] > verticals[:, 1] + 70))

    def test_transparent_input_and_start_only(self):
        with Image.open(self.source) as original:
            pixels = np.array(original.convert('RGBA'))
        pixels[pixels[:, :, 0] > 100] = [0, 0, 0, 0]
        Image.fromarray(pixels).save(self.source)
        path = self.invoke('starts.png', '--dots', 'start', '--dot-color', '#1122aa')
        with Image.open(path) as result:
            self.assertEqual(result.getpixel((0, 0)), (0, 0, 0, 0))
            self.assertEqual(result.getpixel((26, 33)), (17, 34, 170, 255))
            self.assertEqual(result.getpixel((116, 33)), (0, 0, 0, 255))

    def test_missing_text_or_incompatible_options(self):
        for args in ([], ['--text', self.text, '--face', '1'],
                     ['--text', self.text, '--weight', '700'],
                     ['--text', self.text, '--font', 'other.ttf']):
            path = self.folder / 'invalid.png'
            argv = ['plot_font.py', '--image', str(self.source), '--output', str(path), *args]
            with patch('sys.argv', argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
            self.assertFalse(path.exists())

    def test_short_projections_have_visible_gaps_and_soft_edges(self):
        from PIL import ImageFont
        from catalog_data import HERE
        font = ImageFont.truetype(str(HERE.parent / 'assets/NotoSansJP-VF.ttf'), 200)
        font.set_variation_by_axes([700])
        canvas = Image.new('RGBA', (480, 260), '#e4e4e4')
        ImageDraw.Draw(canvas).text((36, 0), '書簡', font=font, fill='black')
        canvas.save(self.source)
        glyphs = json.loads(self.invoke('small.json', text='書簡').read_text())['characters']
        for glyph, vertical, bar in [(glyphs[0], 7, 10), (glyphs[1], 15, 18)]:
            a = np.array(glyph['strokes'][vertical - 1][2:])
            b = np.array(glyph['strokes'][bar - 1][:2])
            with self.subTest(char=glyph['character']):
                self.assertGreaterEqual(np.linalg.norm(a - b) - 2 * glyph['radius'], 1)
        fade = self.invoke('light.png', '--glyph-opacity', '25', '--dots', 'none', text='書簡')
        with Image.open(fade) as image:
            self.assertGreater(len(image.getcolors()), 2)

    def test_short_bamboo_stroke_in_installed_fonts(self):
        from fontTools.ttLib import TTCollection
        from PIL import ImageFont
        from test_font_components import installed_test_fonts
        from image_plot import map_text
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as faces:
                idx = next(i for i, face in enumerate(faces.fonts)
                           if face['name'].getDebugName(6) == name)
                font = ImageFont.truetype(str(path), 196, index=idx)
                canvas = Image.new('RGB', (260, 258), '#e8e8e8')
                ImageDraw.Draw(canvas).text((16, 0), '簡', font=font, fill='black')
                glyph = map_text(canvas, '簡')['characters'][0]
                self.assertEqual(len(glyph['strokes']), 18)
                x, y, u, v = glyph['box']
                a, b = np.array(glyph['strokes'][2]).reshape(2, 2)
                self.assertTrue(x < a[0] < b[0] < (x+u)/2)
                self.assertTrue(y < a[1] < b[1] < y + (v-y)/3)
                self.assertGreater(np.linalg.norm(a-b), 2*glyph['radius'])

    def test_contrast_not_luminance(self):
        # Red and green have nearly identical L values in Pillow.
        with Image.open(self.source) as original:
            ink = np.asarray(original)[:, :, 0] == 0
        reference = json.loads(self.invoke('normal.json').read_text())['characters']
        for paper, color in [('#132538', 'white'), ('#00ff0010', '#ffffffff'),
                             ('#00000000', 'white'), ('#ff0000', '#008200')]:
            with self.subTest(paper=paper, color=color):
                image = Image.new('RGBA', (269, 260), paper)
                image.paste(color, mask=Image.fromarray(ink))
                image.save(self.source)
                result = json.loads(self.invoke('color.json').read_text())['characters']
                self.assertEqual(result, reference)
                path = self.invoke('mask.png', '--background', 'transparent',
                                   '--glyph-opacity', '100', '--dots', 'none')
                with Image.open(path) as layer:
                    np.testing.assert_array_equal(np.asarray(layer)[:, :, 3], ink * 255)

    def test_faint_background_variation_is_not_text(self):
        image = Image.new('RGB', (120, 60), '#eeeeee')
        ImageDraw.Draw(image).rectangle((10, 20, 110, 34), fill='#ebebeb')
        image.save(self.source)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke('invalid.png', text='一')
        self.assertFalse((self.folder / 'invalid.png').exists())

    def test_small_glyphs_keep_each_bar(self):
        from image_plot import map_text
        for w in (22, 30):
            image = Image.new('RGB', (2*w, 40), 'white')
            draw = ImageDraw.Draw(image)
            for x in (1, w+1):
                draw.rectangle((x+2, 5, x+w-5, 7), fill='black')
                draw.rectangle((x, 20, x+w-3, 22), fill='black')
            for g in map_text(image, '二二')['characters']:
                self.assertGreaterEqual(g['radius'], .5)
                for (x, y, u, v), center in zip(g['strokes'], (6.5, 21.5)):
                    self.assertAlmostEqual(y, center, delta=.6)
                    self.assertAlmostEqual(v, center, delta=.6)
                    self.assertGreater(u-x, w*.5)

    def test_interleaved_columns_with_separate_ink(self):
        # Projections overlap by 3px. No stroke crosses the other glyph.
        image = Image.new('RGB', (176, 140), 'white')
        draw = ImageDraw.Draw(image)
        for x, y in [(6, 8), (86, 28)]:
            draw.rectangle((x+9, y, x+73, y+10), fill='black')
            draw.rectangle((x, y+65, x+82, y+75), fill='black')
        image.save(self.source)
        a, b = json.loads(self.invoke('narrow.json', text='二二').read_text())['characters']
        self.assertEqual(a['box'], [6, 8, 89, 84])
        self.assertEqual(b['box'], [86, 28, 169, 104])
        for glyph, top in [(a, 8), (b, 28)]:
            for stroke, offset in zip(glyph['strokes'], [0, 65]):
                for y in stroke[1::2]:
                    self.assertAlmostEqual(y, top+offset+5.5, delta=1)

    def test_offset_middle_bar(self):
        from image_plot import map_text
        # The short central bar sits higher than in the reference.
        image = Image.new('RGB', (180, 160), 'white')
        draw = ImageDraw.Draw(image)
        for x, y in [(24, 15), (34, 64), (10, 141)]:
            draw.rectangle((x, y-5, 179-x, y+4), fill='black')
        glyph = map_text(image, '三')['characters'][0]
        for (x, y, u, v), left, axis in zip(glyph['strokes'], [24, 34, 10], [15, 64, 141]):
            self.assertAlmostEqual(y, axis, delta=1)
            self.assertAlmostEqual(v, axis, delta=1)
            self.assertLess(x, left+9)
            self.assertGreater(u, 180-left-9)

    def test_independent_marks_cannot_share_a_component(self):
        from image_plot import map_text
        from PIL import ImageFont
        from catalog_data import HERE
        font = ImageFont.truetype(str(HERE.parent / 'assets/NotoSansJP-VF.ttf'), 160)
        font.set_variation_by_axes([400])
        image = Image.new('L', (200, 210), 255)
        draw = ImageDraw.Draw(image)
        draw.text((10, 0), 'セ', font=font, fill=0)
        # A display face can use round voicing marks at equal height.
        for x in (118, 144):
            draw.ellipse((x, 15, x+21, 36), fill=0)
        strokes = map_text(image, 'ゼ')['characters'][0]['strokes']
        for stroke, left in zip(strokes[-2:], (118, 144)):
            for x, y in np.array(stroke).reshape(2, 2):
                self.assertLess(np.hypot(x-left-11, y-26), 11)
            self.assertGreater(stroke[3]-stroke[1], 3)

    def test_dense_starts_remain_separate(self):
        from image_plot import map_text
        from PIL import ImageFont
        from catalog_data import HERE
        font = ImageFont.truetype(str(HERE.parent / 'assets/NotoSansJP-VF.ttf'), 196)
        font.set_variation_by_axes([400])
        image = Image.new('L', (235, 260), 255)
        ImageDraw.Draw(image).text((12, 0), '鬱', font=font, fill=0)
        g = map_text(image, '鬱')['characters'][0]
        self.assertEqual(len(g['strokes']), 29)
        # The two diagonal strokes in the right-hand 木 start on
        # opposite sides of its vertical stem.
        self.assertGreater(g['strokes'][13][0] - g['strokes'][12][0], 3)
