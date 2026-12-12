"""Exercise the custom-font path using redistributable variable-font instances."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont

from PIL import Image

from containment import InkBoundary
from geometry import SamplingPen
from plot_font import center_stem_entrance, fit_box_end, fit_ei_junctions, fit_junction_disk, font_weight, generate, main, normalize_kana_input, to_svg
from winding_mask import winding_mask
from precompute import HERE


class CustomFontTests(unittest.TestCase):
    def test_person_branch_and_heart_strokes_at_two_weights(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            for weight in (100, 400):
                with self.subTest(weight=weight):
                    data = generate(font, '人心人', font_weight(font, weight))
                    person = np.array(data['glyphs']['人']['strokes'])
                    # The right fall starts at the visible branch in both instances.
                    self.assertTrue(114 < person[1, 0] < 126 and 69 < person[1, 1] < 87)
                    self.assertLess(person[0, 2], person[1, 0])
                    self.assertLess(person[1, 0], person[1, 2])
                    heart = data['glyphs']['心']
                    pen = SamplingPen()
                    parse_path(heart['outline'], pen)
                    parts = [InkBoundary([np.array(path)], find_faces=False) for path in pen.paths]
                    owners = []
                    for row in heart['strokes']:
                        pair = np.reshape(row, (2, 2))
                        match = [i for i, ink in enumerate(parts) if (ink.room(pair) > 0).all()]
                        self.assertEqual(len(match), 1)
                        owners.extend(match)
                    self.assertEqual(len(set(owners)), 4)
                    left, hook, upper, right = heart['strokes']
                    self.assertLess(left[0], hook[0])
                    self.assertLess(upper[1], hook[1])
                    self.assertGreater(right[0], hook[0])
                    self.assertGreater(right[3], right[1])
                    self.assertGreater(parts[owners[1]].hi[:, 1].max() - hook[3], 12)
                    data['font'] = {'weight': weight}
                    svg = ET.fromstring(to_svg(data))
                    self.assertEqual(len(svg.findall('.//{*}circle')), 16)

    def test_ei_merged_junctions(self):
        # A single outline contains the hooked stem and the two right branches.
        outline = np.array([(50,60),(102,60),(102,90),(131,121),(160,90),(167,97),
                            (139,128),(185,169),(179,177),(102,106),(102,180),
                            (80,180),(80,172),(94,172),(94,68),(50,68),(50,60)], float)
        glyph = {'strokes': [[0]*4, [55,64,84,176], [0]*4,
                             [162,96,125,118], [125,118,180,172]], 'radii': [[2,2]]*5}
        fit_ei_junctions(glyph, [outline], InkBoundary([outline], find_faces=False))
        np.testing.assert_allclose(glyph['strokes'][4][:2], [98,98], atol=5)
        np.testing.assert_allclose(glyph['strokes'][3][2:], [132,127], atol=4)

    def test_box_protrusion_preserves_the_closing_bar(self):
        outline = np.array([(60,60),(180,60),(180,182),(170,182),(170,170),(70,170),
                            (70,182),(60,182),(60,60)], float)
        hole = np.array([(70,70),(70,160),(170,160),(170,70),(70,70)], float)
        contours = [outline, hole]
        glyph = {'strokes': [[65,65,65,178],[65,65,175,165],[65,165,175,165]], 'radii': [[3,3]]*3}
        fit_box_end(glyph, winding_mask(contours, 240, 1), InkBoundary(contours, find_faces=False))
        self.assertGreater(glyph['strokes'][1][3], 177)
        self.assertEqual(glyph['strokes'][2], [65,165,175,165])

    def test_subpixel_junction_stays_local_and_inside(self):
        contour = np.array([(0,0),(10,0),(10,30),(0,30),(0,0)], float)
        ink = InkBoundary([contour], find_faces=False)
        point = fit_junction_disk(ink, np.array([7.5,15.5]), 3.58)
        self.assertIsNotNone(point)
        self.assertGreaterEqual(ink.room(point[None])[0], 3.58 + .16)
        self.assertLessEqual(np.linalg.norm(point - [7.5,15.5]), 2)
        self.assertIsNone(fit_junction_disk(ink, np.array([10.5,15.5]), 3.58))

    def test_box_tip_on_stem_barely_wider_than_disk(self):
        outline = np.array([(60,60),(178.67,60),(178.67,182),(170.58,182),
                            (170.58,166),(70,166),(70,182),(60,182),(60,60)])
        hole = np.array([(70,70),(70,159),(170.58,159),(170.58,70),(70,70)])
        contours = [outline, hole]
        glyph = {'strokes': [[65,65,65,177],[65,65,174.25,162.5],[65,162.5,174.25,162.5]],
                 'radii': [[4,4]]*3}
        ink = InkBoundary(contours, find_faces=False)
        fit_box_end(glyph, winding_mask(contours, 240, 1), ink)
        tip = np.array(glyph['strokes'][1][2:])
        self.assertAlmostEqual(tip[0], 174.625, delta=.01)
        self.assertGreater(tip[1], 177)
        self.assertGreater(ink.room(tip[None])[0], 4)
        self.assertEqual(glyph['strokes'][2][2:], [174.25,162.5])

    def test_new_sample_characters_at_two_weights(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            for weight in (100, 400):
                with self.subTest(weight=weight):
                    data = generate(font, '永口が', weight)
                    ei, box, kana = [np.array(data['glyphs'][c]['strokes']) for c in '永口が']
                    self.assertEqual([len(ei), len(box), len(kana)], [5,3,5])
                    # In this font the fifth stroke has an independent, high entrance.
                    self.assertTrue(np.all(ei[4,:2] + [8,25] < ei[3,2:]))
                    self.assertLess(ei[1,2], ei[4,0])
                    self.assertGreater(box[1,3], box[2,3] + 6)
                    for mark in kana[3:]:
                        self.assertTrue(np.all(mark[2:] > mark[:2]))
                    self.assertGreater(kana[4,0], kana[3,2])
                    self.assertLess(kana[4,1], kana[3,1])

    def test_flared_entrance_follows_the_narrow_stem(self):
        outline = np.array([(90,50),(110,50),(110,54),(102,58),(102,110),
                            (90,110),(90,50)], dtype=float)
        ink = InkBoundary([outline], find_faces=False)
        mask = winding_mask([outline], 240, 1)
        glyph = {'strokes': [[106,53,96,105]], 'radii': [[2,2]]}
        center_stem_entrance(glyph, 0, mask, ink)
        self.assertEqual(glyph['strokes'][0], [96,53,96,105])

    def test_combining_kana_preserve_compatibility_kanji(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            expected = generate(font, 'がぱ神ガパが', 400)
            actual = generate(font, 'か\u3099は\u309a神カ\u3099ハ\u309aが', 400)
            self.assertEqual(actual, expected)
            self.assertEqual(actual['text'], 'がぱ神ガパが')
            self.assertIn('神', actual['glyphs'])
            with self.assertRaisesRegex(ValueError, '筆順原本'):
                generate(font, '\u3099', 400)

    def test_width_and_combining_forms_preserve_other_characters(self):
        for variant in ('ｶﾞﾊﾟ', 'ｶ\u3099ﾊ\u309a', 'カﾞハﾟ'):
            self.assertEqual(normalize_kana_input('神' + variant + '𠮟'), '神ガパ𠮟')
        self.assertEqual(normalize_kana_input('ｷｬｰ神Ａ①゛゜'), 'キャー神Ａ①゛゜')

    def test_unreviewed_bars_and_unresolved_short_stroke(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, '鱏鱓碑繫', 400)['glyphs']
        for c in '鱏鱓':
            upper, lower = glyphs[c]['strokes'][20:22]
            self.assertLess(upper[1]+12, lower[1])
            self.assertLess(lower[0], upper[0])
            self.assertLess(upper[2], lower[2])
            self.assertNotIn('reviewWarnings', glyphs[c])
        frame = glyphs['碑']['strokes']
        self.assertEqual(frame[6][2:], frame[9][:2])
        self.assertEqual(frame[7][2:], frame[9][2:])
        self.assertGreater(frame[9][1]-frame[8][1], 20)
        self.assertIn({'kind': 'shortened-stroke', 'strokes': [9]}, glyphs['繫']['reviewWarnings'])

    def test_unreviewed_falling_tip(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyph = generate(font, '萊', 400)['glyphs']['萊']
        # Independently measured center of the short exposed tip section.
        np.testing.assert_allclose(glyph['strokes'][10][2:], [188.41, 184.66], atol=.2)

    def test_missing_input_and_weight_range(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            with self.assertRaisesRegex(ValueError, '筆順原本'):
                generate(font, ' ', 400)
            with self.assertRaisesRegex(ValueError, '筆順原本に文字がありません: 觶郗'):
                generate(font, '觶人郗觶', 400)
            with self.assertRaisesRegex(ValueError, '字形'):
                generate(font, '\U0010ffff', 400)
            with self.assertRaisesRegex(ValueError, '範囲'):
                font_weight(font, -1)


class ImageOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        # Known opposite-winding hole and unequal radii, independent of fitting.
        self.glyph = {'outline': 'M20 20H220V220H20Z M80 80V160H160V80Z',
                      'strokes': [[40, 40, 200, 40]], 'radii': [[2, 4]]}

    def export(self, suffix, *options):
        output = self.directory / ('sample.' + suffix)
        argv = ['plot_font.py', '--font', str(HERE.parent / 'assets/NotoSansJP-VF.ttf'),
                '--text', '口口', '--output', str(output), *options]
        data = {'text': '口口', 'glyphs': {'口': self.glyph}, 'source': {'name': 'KanjiVG'}}
        with patch('sys.argv', argv), patch('plot_font.generate', return_value=data):
            main()
        return output

    def test_png_defaults_repetition_and_hole(self):
        with Image.open(self.export('png')) as image:
            self.assertEqual(image.format, 'PNG')
            self.assertEqual(image.size, (2400, 1200))
            rgba = image.convert('RGBA')
            for dx in (0, 1200):
                self.assertEqual(rgba.getpixel((dx + 600, 600)), (255, 255, 255, 255))
                self.assertEqual(rgba.getpixel((dx + 200, 200)), (224, 24, 35, 255))
                self.assertEqual(rgba.getpixel((dx + 1000, 200)), (224, 24, 35, 255))
                self.assertEqual(rgba.getpixel((dx + 600, 200)), (197, 197, 198, 255))

    def test_png_transparent_start_only_at_double_radius(self):
        with Image.open(self.export('png', '--background', 'transparent', '--dots', 'start',
                                    '--dot-color', '#0066cc', '--dot-size', '200',
                                    '--glyph-opacity', '0')) as image:
            self.assertEqual(image.getpixel((217, 200)), (0, 102, 204, 255))
            for x in (225, 600, 1000):
                self.assertEqual(image.getpixel((x, 200))[3], 0)

    def test_png_translucent_ink_without_dots(self):
        with Image.open(self.export('png', '--background', 'transparent', '--dots', 'none')) as image:
            self.assertEqual(image.getpixel((200, 200)), (23, 25, 27, 64))
            self.assertEqual(image.getpixel((600, 600))[3], 0)

    def test_svg_defaults_and_end_only(self):
        old = ET.parse(self.export('svg'))
        self.assertIsNone(old.find('{*}rect'))
        self.assertEqual(old.find('.//{*}path').get('fill'), '#c4c4c4')
        self.assertEqual(old.find('.//{*}circle').get('fill'), '#df1422')
        tree = ET.parse(self.export('svg', '--dots', 'end', '--dot-size', '50',
                                   '--dot-color', '0123ab', '--background', 'white',
                                   '--glyph-opacity', '40'))
        self.assertIsNotNone(tree.find('{*}rect'))
        self.assertEqual(float(tree.find('.//{*}path').get('fill-opacity')), .4)
        circles = tree.findall('.//{*}circle')
        self.assertEqual(len(circles), 2)
        for circle in circles:
            self.assertEqual(circle.get('cx'), '200')
            self.assertEqual(float(circle.get('r')), 2)
            self.assertEqual(circle.get('fill'), '#0123ab')

    def test_reject_invalid_settings_before_writing(self):
        for suffix, flag, value in [('png', '--dot-color', 'blue'), ('png', '--dot-size', '0'),
                                    ('png', '--glyph-opacity', '101'), ('json', '--dots', 'end')]:
            with self.subTest(flag=flag), patch('sys.stderr', io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    self.export(suffix, flag, value)
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse((self.directory / ('sample.' + suffix)).exists())
