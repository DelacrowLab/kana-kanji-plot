"""Geometry fixtures plus integration checks with locally installed Japanese fonts."""
import os
from pathlib import Path
import unicodedata
import unittest

import numpy as np
from fontTools.ttLib import TTCollection, TTFont

from font_components import diagonal_on_bar, folded_arm, roof_end
from car_bamboo import measure_frame
from catalog_data import load_catalog
from containment import InkBoundary
from plot_font import generate, gothic_reviews, remaining_findings, review_signature
from rei_component import hook_and_stem
from precompute import HERE
from winding_mask import winding_mask


class ComponentGeometryTests(unittest.TestCase):
    def test_verified_join_only_clears_the_reviewed_pair_and_geometry(self):
        commands = ['M0,0 L1,1', 'M1,1 L2,2']
        glyph = {'outline': 'M0,0 L2,2', 'strokes': [[0, 0, 1, 1], [1, 1, 2, 2]]}
        joined = ('nearby-endpoints', (1, 2))
        other = ('shortened-stroke', (2,))
        issues = [joined, other]
        review = {'signature': review_signature(glyph, commands), 'issues': [[joined[0], [1, 2]]]}
        self.assertEqual(remaining_findings(issues, review, glyph, commands), [other])
        for changed in (dict(glyph, outline='M0,0 L3,2'), dict(glyph, radii=[[2, 2], [2, 2]]),
                        dict(glyph, strokes=[[0, 0, 1, 1], [0, 1, 2, 2]])):
            self.assertEqual(remaining_findings(issues, review, changed, commands), issues)
        self.assertEqual(remaining_findings(issues, review, glyph, commands[::-1]), issues)

    def test_rei_keeps_a_diagonal_lower_form(self):
        mask = np.zeros((480, 480), dtype=bool)
        mask[60:66, 60:135] = True
        for offset in range(54):
            mask[64+offset, 129-offset:135-offset] = True
        for offset in range(28):
            mask[97+offset, 79+offset:85+offset] = True
        self.assertIsNone(hook_and_stem(mask, [32, 31], 3))

    def test_car_frame_requires_four_closed_windows(self):
        mask = np.zeros((240, 240), dtype=bool)
        for y in (60, 80, 100, 120, 140):
            mask[y-3:y+3, 80:141] = True
        for x in (83, 110, 138):
            mask[80:121, x-3:x+3] = True
        mask[51:151, 107:113] = True
        strokes = np.array([[80,60,140,60],[83,80,83,100],[83,80,138,100],
                            [83,100,138,100],[83,100,138,100],[80,140,140,140],[110,51,110,151]])
        reference = strokes.astype(float).reshape(-1,2,2)
        reference[4,:,1] = 120
        rows, rails, _, _ = measure_frame(mask, reference, strokes)
        np.testing.assert_allclose(rows, [80,100,120])
        np.testing.assert_allclose(rails, [83,110,138])
        mask[90:94, 79:87] = False
        self.assertIsNone(measure_frame(mask, reference, strokes))

    def test_reversal_belongs_to_curved_arm_at_different_widths(self):
        stem = np.array([[62, 50], [62, 155]])
        for thickness in (4, 8, 12):
            with self.subTest(thickness=thickness):
                mask = np.zeros((240, 240), dtype=bool)
                mask[50:156, 62-thickness//2:62+thickness//2] = True
                for y in range(50, 149):
                    x = 87+abs(y-95)//2
                    mask[y, x-thickness//2:x+thickness//2] = True
                bend = folded_arm(mask, np.array([83, 94]), stem)
                np.testing.assert_allclose(bend, [87, 95.5], atol=1)
                mask[95, 80:110] = False
                self.assertIsNone(folded_arm(mask, np.array([83, 94]), stem))

    def test_diagonal_must_join_the_bar_in_ink(self):
        head = np.array([[52,40],[60,40],[78,70],[70,70],[52,40]], dtype=float)
        stroke = [58,44,90,95]
        for top in (68, 75):
            bar = np.array([[40,top],[130,top],[130,top+8],[40,top+8],[40,top]], dtype=float)
            pieces = [head, bar]
            mask = winding_mask(pieces, 240, 1)
            ink = InkBoundary(pieces, find_faces=False)
            target = diagonal_on_bar(mask, stroke, [43,top+4,127,top+4], 2.5, 1, ink)
            if top == 68:
                np.testing.assert_allclose(target, [75.2,72], atol=1)
            else:
                self.assertIsNone(target)

    def test_roof_requires_exposed_lower_end(self):
        left = [64,60,64,84]
        right = [64,60,140,60]
        def rail(bottom):
            return np.array([[60,56],[144,56],[144,bottom],[136,bottom],
                             [136,64],[68,64],[68,88],[60,88],[60,56]],dtype=float)
        for bottom in (88, 144):
            wall = rail(bottom)
            result = roof_end(winding_mask([wall],240,1), left, right, 3,
                              InkBoundary([wall],find_faces=False))
            if bottom == 88:
                np.testing.assert_allclose(result,[140,84.4])
            else:
                self.assertIsNone(result)


def installed_test_fonts():
    # Exercise the named face even when a collection also contains UI variants.
    windows = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/YuGothR.ttc'
    office = Path('/Applications/Microsoft Word.app/Contents/Resources/DFonts/YuGothR.ttc')
    for path in (windows, office):
        if path.is_file():
            yield path, 'YuGothic-Regular'
            break
    for path in Path('/System/Library/Fonts').glob('*W3.ttc'):
        if '角ゴシック' in unicodedata.normalize('NFC', path.name):
            yield path, 'HiraKakuProN-W3'
            break


class InstalledFontTests(unittest.TestCase):
    def test_short_strokes_stay_between_their_own_supports(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '髟髭夏嗄齏', None)['glyphs']
                for char in '髟髭':
                    with self.subTest(char=char):
                        bar, bent, slant = glyphs[char]['strokes'][4:7]
                        self.assertAlmostEqual(bent[1], bar[1], delta=3)
                        self.assertLess(slant[1], bent[3])
                        self.assertLess(bent[3], slant[3])
                        self.assertAlmostEqual(bent[2], np.interp(bent[3], slant[1::2], slant[::2]), delta=3)
                for char, first in {'夏': 1, '嗄': 4}.items():
                    with self.subTest(char=char):
                        top, short, frame = glyphs[char]['strokes'][first-1:first+2]
                        self.assertAlmostEqual(short[1], top[1], delta=3)
                        self.assertAlmostEqual(short[3], frame[1], delta=3)
                        self.assertGreater(short[2], frame[0] + 8)
                rows = glyphs['齏']['strokes']
                self.assertAlmostEqual(rows[3][3], rows[4][1], delta=3)
                self.assertLess(rows[4][1] + 8, rows[4][3])
                self.assertLess(rows[4][3], rows[11][1])

    def test_fighting_gate_bars_span_both_sides_of_their_stems(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                rows = generate(font, '鬮', None)['glyphs']['鬮']['strokes']
                for left, right in ((2, 6), (4, 8), (5, 9)):
                    self.assertAlmostEqual(rows[left-1][1], rows[right-1][1], delta=3)
                    for number, stem in ((left, 3), (right, 7)):
                        x, y, end, bottom = rows[number-1]
                        axis = rows[stem-1][0]
                        self.assertLess(x, axis - 6)
                        self.assertGreater(end, axis + 6)
                        self.assertAlmostEqual(y, bottom, delta=2)

    def test_clan_top_and_pure_fold_are_not_truncated_at_other_stems(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '氏祇浄', None)['glyphs']
                for char, first in {'氏': 1, '祇': 6}.items():
                    with self.subTest(char=char):
                        top, side, middle, right = glyphs[char]['strokes'][first-1:first+3]
                        self.assertGreater(top[0], right[0] + 12)
                        self.assertAlmostEqual(side[1], top[3], delta=3)
                        self.assertLess(side[1], middle[1] - 15)
                fold, _, lower, stem = glyphs['浄']['strokes'][5:9]
                self.assertLess(fold[0], stem[0] - 18)
                self.assertAlmostEqual(fold[0], lower[0], delta=10)
                self.assertEqual(len({r for pair in glyphs['浄']['radii'] for r in pair}), 1)

    def test_noto_lower_stem_crosses_the_frame_and_reaches_the_rising_bar(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '勵礪遇', 400)['glyphs']
        published = load_catalog(HERE / 'combined.json')['glyphs']
        for char, number in {'勵': 12, '礪': 17, '遇': 7}.items():
            with self.subTest(char=char):
                for glyph in (generated[char], published[char]):
                    top, stem, bar = glyph['strokes'][number-2:number+1]
                    self.assertGreater(stem[3], top[1] + 12)
                    self.assertAlmostEqual(stem[3], np.interp(stem[2], bar[::2], bar[1::2]), delta=2)
                self.assertEqual(generated[char]['strokes'], published[char]['strokes'])

    def test_hole_and_sheep_starts_do_not_move_to_the_next_stroke(self):
        for path, name in installed_test_fonts():
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '義蟻議竇', None)['glyphs']
                for char, number in {'義': 4, '蟻': 10, '議': 11}.items():
                    with self.subTest(face=name, char=char):
                        top, stem, middle = glyphs[char]['strokes'][number-2:number+1]
                        self.assertAlmostEqual(stem[1], top[1], delta=3)
                        self.assertLess(stem[1], middle[1] - 7)
                dot, _, roof, left, right = glyphs['竇']['strokes'][:5]
                self.assertLess(left[0], dot[2] - 6)
                self.assertGreater(right[0], dot[2] + 6)
                self.assertLess(left[2], left[0] - 20)
                self.assertGreater(right[2], right[0] + 20)
                self.assertGreater(right[3], roof[1] + 4)

    def test_frames_reach_their_own_corners(self):
        for path, name in installed_test_fonts():
            if name == 'YuGothic-Regular':
                upper = {'嬪': 11, '擯': 11, '檳': 12, '濱': 11}
                lower = {'嗄': 6, '廈': 6, '俔': 3}
            else:
                upper = {'賁': 6, '驀': 4, '遉': 3}
                lower = {'厦': 5}
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, ''.join(upper) + ''.join(lower), None)['glyphs']
                for char, first in upper.items():
                    with self.subTest(face=name, char=char):
                        left, top, inner = glyphs[char]['strokes'][first-1:first+2]
                        for start in (left, top):
                            self.assertAlmostEqual(start[0], inner[0], delta=3)
                            self.assertLess(start[1], inner[1] - 6)
                for char, first in lower.items():
                    with self.subTest(face=name, char=char):
                        left, _, _, inner, base = glyphs[char]['strokes'][first-1:first+4]
                        for x, y in (left[2:], base[:2]):
                            self.assertAlmostEqual(x, inner[0], delta=3)
                            self.assertAlmostEqual(y, base[3], delta=3)
                            self.assertGreater(y, inner[1] + 6)

    def test_lower_sloping_bar_reaches_the_dot_in_yu_component(self):
        for path, name in installed_test_fonts():
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '齲嘱', None)['glyphs']
                for char, glyph in glyphs.items():
                    with self.subTest(face=name, char=char):
                        stem, bar, dot = glyph['strokes'][-3:]
                        self.assertAlmostEqual(stem[2], stem[0], delta=3)
                        self.assertAlmostEqual(stem[3], np.interp(stem[2], bar[::2], bar[1::2]), delta=3)
                        self.assertGreater(bar[2], stem[2] + 6)
                        self.assertTrue(dot[1] <= bar[3] <= dot[3])
                        self.assertAlmostEqual(bar[2], np.interp(bar[3], dot[1::2], dot[::2]), delta=3)

    def test_noto_insect_inner_fold_starts_at_the_left_tip(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '蚋', 400)['glyphs']['蚋']
        published = load_catalog(HERE / 'combined.json')['glyphs']['蚋']
        for glyph in (generated, published):
            falling_left, falling_right = glyph['strokes'][8:10]
            self.assertLess(falling_right[0], falling_left[0] - 15)
            self.assertLess(falling_right[1], falling_left[1] - 20)
        self.assertEqual(generated['strokes'], published['strokes'])

    def test_halberd_stem_and_insect_reach_their_own_strokes(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '箴蠏叢', None)['glyphs']
                diagonal = glyphs['箴']['strokes'][12]
                bar = glyphs['箴']['strokes'][7]
                self.assertLess(diagonal[1], bar[1] - 8)
                stem, rising, dot = glyphs['蠏']['strokes'][3:6]
                self.assertGreater(stem[3], glyphs['蠏']['strokes'][2][3] + 20)
                self.assertAlmostEqual(stem[3], np.interp(stem[2], rising[::2], rising[1::2]), delta=3)
                self.assertLessEqual(rising[2], max(dot[0], dot[2]) + 1)
                self.assertGreaterEqual(rising[3], dot[1] - 1)
                upper_dot, vertical = glyphs['叢']['strokes'][5:9:3]
                self.assertLess(upper_dot[1], vertical[1] - 6)

    def test_yi_component_keeps_three_starts_below_the_box(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '易錫賜', None)['glyphs']
                for char, glyph in glyphs.items():
                    with self.subTest(char=char):
                        bottom, _, hook, first, second = glyph['strokes'][-5:]
                        self.assertGreater(hook[1], bottom[1] + 10)
                        self.assertLess(hook[0] + 10, first[0])
                        self.assertLess(first[0] + 10, second[0])
                        for start in (first, second):
                            self.assertAlmostEqual(start[1], hook[1], delta=4)

    def test_yu_rei_review_targets_the_short_hook_not_the_long_stem(self):
        for path, name in installed_test_fonts():
            if name != 'YuGothic-Regular':
                continue
            hooks = {'領': 4, '鴒': 4, '冷': 6, '怜': 7, '嶺': 7, '零': 12, '齡': 19}
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, ''.join(hooks), None)['glyphs']
            for c, number in hooks.items():
                with self.subTest(char=c):
                    hook, stem = glyphs[c]['strokes'][number-1:number+1]
                    self.assertGreater(hook[2], stem[2])
                    self.assertLess(hook[3], stem[3])
                    for n, side, _, target in gothic_reviews()[name][c]['points']:
                        if (n, side) == (number, 1):
                            self.assertEqual(target, hook[2:])

    def test_short_thread_dot_and_fish_cap_stay_on_their_components(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '縵繽鯊', None)['glyphs']
                for char in '縵繽':
                    rows = glyphs[char]['strokes']
                    dot, stem = rows[2:4]
                    self.assertLess(dot[0], rows[1][2])
                    self.assertGreater(dot[2], dot[0] + 4)
                    self.assertLess(dot[2], stem[0] + 32)
                sand, fish = glyphs['鯊']['strokes'][6:8]
                self.assertLess(sand[3], fish[3] - 12)
                self.assertGreater(sand[2], fish[2] + 12)

    def test_guest_top_bar_extends_past_the_vertical_stem(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '嬪擯檳殯濱繽', None)['glyphs']
                for char, glyph in glyphs.items():
                    with self.subTest(char=char):
                        bar, stem, _, fall = glyph['strokes'][-11:-7]
                        self.assertGreater(bar[2], stem[0] + 15)
                        self.assertAlmostEqual(bar[1], bar[3], delta=2)
                        self.assertGreater(fall[1], bar[1] + 5)

    def test_frame_closure_uses_the_bottom_row_and_outer_walls(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '堺相', None)['glyphs']
                left, fold, divider, middle, bottom = glyphs['堺']['strokes'][3:8]
                self.assertGreater(bottom[3] - middle[3], 15)
                self.assertLess(abs(bottom[0] - left[0]), 2)
                self.assertLess(abs(bottom[1] - bottom[3]), 2)
                self.assertEqual(fold[2:], bottom[2:])
                self.assertGreater(bottom[2] - divider[0], 15)

                # In 相 the right side of 目 visibly continues past its closing bar.
                fold = glyphs['相']['strokes'][5]
                bottom = glyphs['相']['strokes'][8]
                self.assertGreater(fold[3] - bottom[3], 6)
                self.assertLess(abs(fold[2] - bottom[2]), 2)

        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            strokes = generate(font, '旧', 400)['glyphs']['旧']['strokes']
            for horizontal in strokes[3:5]:
                self.assertLess(abs(strokes[2][2] - horizontal[2]), 1)
            self.assertGreater(strokes[2][3] - strokes[4][3], 6)

    def test_noto_ran_keeps_its_three_horizontal_rows(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            strokes = generate(font, '欄', 400)['glyphs']['欄']['strokes']
        fold, middle, bottom = strokes[14:17]
        self.assertGreater(middle[1] - fold[1], 8)
        self.assertGreater(bottom[1] - middle[1], 8)
        self.assertEqual(fold[2:], bottom[2:])

    def test_inner_frames_keep_their_own_rows_in_initial_generation(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, '油画賓袖', 400)['glyphs']
        for character, fold, middle in (('油', 5, 7), ('賓', 10, 11), ('袖', 7, 9)):
            with self.subTest(character=character):
                glyph = glyphs[character]
                self.assertGreater(glyph['strokes'][middle - 1][1] -
                                   glyph['strokes'][fold - 1][1], 8)
        strokes = glyphs['画']['strokes']
        self.assertLess(strokes[1][1], strokes[4][1] - 8)
        self.assertAlmostEqual(strokes[1][1], strokes[2][1], delta=1)

    def test_yu_yuzu_and_sode_start_at_the_top_of_the_frame(self):
        for path, name in installed_test_fonts():
            if name != 'YuGothic-Regular':
                continue
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '柚袖', None)['glyphs']
            for character, left, fold, middle in (('柚', 5, 6, 8), ('袖', 6, 7, 9)):
                with self.subTest(character=character):
                    strokes = glyphs[character]['strokes']
                    self.assertEqual(strokes[left - 1][:2], strokes[fold - 1][:2])
                    self.assertGreater(strokes[middle - 1][1] - strokes[left - 1][1], 8)

    def test_sound_component_keeps_its_right_diagonal(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                vertical, top_bar, left_dot, diagonal, lower_bar = generate(
                    font, '響', None)['glyphs']['響']['strokes'][11:16]
                self.assertGreater(diagonal[0] - vertical[0], 20)
                self.assertAlmostEqual(diagonal[1], top_bar[1], delta=2)
                self.assertAlmostEqual(diagonal[3], lower_bar[1], delta=2)

    def test_silk_folds_finish_at_separate_junctions(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '糸線蘿', None)['glyphs']
                for character, offset in (('糸', 0), ('線', 0), ('蘿', 8)):
                    with self.subTest(character=character):
                        first, second, dot, upright = glyphs[character]['strokes'][offset:offset+4]
                        self.assertLess(first[3], upright[1] - 6)
                        self.assertGreater(second[2], upright[0] + 9)
                        self.assertLess(abs(second[3] - upright[1]), 9)
                        self.assertLess(abs(second[2] - (dot[0] + dot[2])/2), 8)

    def test_noto_compact_silk_bars_reach_the_right_slant(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, '素繁', 400)['glyphs']
        for character, offset in (('素', 4), ('繁', 10)):
            second, dot, upright = glyphs[character]['strokes'][offset+1:offset+4]
            with self.subTest(character=character):
                self.assertGreater(second[2] - upright[0], 12)
                self.assertLess(abs(second[3] - upright[1]), 6)
                fraction = (second[3] - dot[1]) / (dot[3] - dot[1])
                self.assertGreater(fraction, 0)
                self.assertLess(fraction, 1)
                self.assertAlmostEqual(second[2], dot[0] + fraction*(dot[2]-dot[0]), delta=4)

    def test_endpoints_keep_separate_contacts_in_insect_and_dotted_roof(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                if name == 'YuGothic-Regular':
                    strokes = generate(font, '虫', None)['glyphs']['虫']['strokes']
                    upright, rising, dot = (strokes[n-1] for n in (4, 5, 6))
                    self.assertGreater(rising[2] - upright[2], 28)
                    self.assertLess(abs(rising[2] - (dot[0]+dot[2])/2), 10)
                else:
                    strokes = generate(font, '癸', None)['glyphs']['癸']['strokes']
                    dot, upper_bar = strokes[1], strokes[5]
                    self.assertLess(dot[2], upper_bar[0])
                    self.assertLess(dot[3], upper_bar[1] - 6)

    def test_noto_finishes_turtle_crossbar_and_pig_sweep(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, '鬮壕', 400)['glyphs']
        strokes = glyphs['鬮']['strokes']
        self.assertGreater(strokes[22][2] - strokes[16][2], 20)
        strokes = glyphs['壕']['strokes']
        self.assertGreater(strokes[11][2] - strokes[2][2], 10)
        self.assertGreater(strokes[11][3] - strokes[2][3], 2)

    def test_ken_fold_ends_at_the_middle_bar_junction(self):
        def check(font, weight):
            glyph = generate(font, '圏', weight)['glyphs']['圏']
            fold, bar = glyph['strokes'][8:10]
            self.assertGreater(bar[1] - fold[1], 12)
            self.assertEqual(fold[2:], bar[2:])

            # Measure the right wall across the white gap above the junction.
            from fontTools.svgLib.path import parse_path
            from geometry import SamplingPen
            pen = SamplingPen()
            parse_path(glyph['outline'], pen)
            mask = winding_mask([np.asarray(path) for path in pen.paths], 480, 2)
            row = mask[round(fold[1] + bar[1])]
            x = round(2 * bar[2])
            self.assertTrue(row[x])
            left = np.flatnonzero(row[:x] == 0)[-1] + 1
            right = x + np.flatnonzero(row[x:] == 0)[0] - 1
            self.assertLess(abs(bar[2] - (left + right) / 4), 1.25)

        with self.subTest(face='Noto Sans JP'), TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            check(font, 400)
            fold, bar = generate(font, '己', 400)['glyphs']['己']['strokes'][:2]
            self.assertGreater(fold[3] - bar[3], 6)
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                check(next(f for f in collection.fonts if f['name'].getDebugName(6) == name), None)

    def test_rain_dots_and_wing_diagonals_reach_their_own_strokes(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            rain = generate(font, '鱈', 400)['glyphs']['鱈']
        with self.subTest(face='Noto Sans JP'):
            # Measure the exposed left edge of this bar on the printed outline.
            from fontTools.svgLib.path import parse_path
            from geometry import SamplingPen
            pen = SamplingPen()
            parse_path(rain['outline'], pen)
            mask = winding_mask([np.asarray(path) for path in pen.paths], 480, 2)
            x, y = rain['strokes'][15][:2]
            row = mask[round(2 * y)]
            last_empty = np.flatnonzero(row[:round(2 * x)] == 0)[-1]
            clearance = x - (last_empty + 1) / 2
            self.assertLess(abs(clearance - rain['radii'][15][0]), 1)
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                if name == 'YuGothic-Regular':
                    rows = generate(font, '翩', None)['glyphs']['翩']['strokes']
                    self.assertGreater(rows[11][1] - rows[10][1], 35)
                    self.assertGreater(rows[14][1] - rows[13][1], 35)
                else:
                    glyphs = generate(font, '瀚靆', None)['glyphs']
                    rows = glyphs['瀚']['strokes']
                    self.assertGreater(rows[15][1] - rows[14][1], 25)
                    self.assertGreater(rows[15][3] - rows[14][3], 25)
                    outer, shoulder, stem = glyphs['靆']['strokes'][1:4]
                    self.assertEqual(outer[:2], shoulder[:2])
                    self.assertLess(outer[0] + 20, stem[0])
                    self.assertLess(abs(outer[2] - outer[0]), 1)

    def test_ba_leather_component_preserves_its_three_rows(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            strokes = generate(font, '霸', 400)['glyphs']['霸']['strokes']
        turn, middle, lower = strokes[13:16]
        self.assertGreater(turn[3] - turn[1], 10)
        self.assertEqual(turn[2:], middle[2:])
        self.assertEqual(middle[1], middle[3])
        self.assertGreater(lower[1] - middle[1], 10)
        self.assertLess(lower[0], middle[0])
        self.assertGreater(lower[2], middle[2])

    def test_mortar_upper_joint_and_boat_interior(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            rows = generate(font, '臼', 400)['glyphs']['臼']['strokes']
        with self.subTest(face='Noto Sans JP'):
            self.assertEqual(rows[0][2:], rows[1][:2])
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                if name == 'YuGothic-Regular':
                    rows = generate(font, '磐', None)['glyphs']['磐']['strokes']
                    self.assertGreater(rows[3][1], rows[2][1] + 5)
                    self.assertLess(rows[3][3], rows[4][1] - 7)
                else:
                    rows = generate(font, '鬩', None)['glyphs']['鬩']['strokes']
                    self.assertEqual(rows[10][2:], rows[11][:2])
                    self.assertLess(rows[11][1], rows[12][1] - 8)

    def test_repeated_ears_keep_separate_rows(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                rows = generate(font, '攝', None)['glyphs']['攝']['strokes']
                for start in (9, 15):
                    top, _, first, second, bottom = rows[start:start + 5]
                    for coordinate in (1, 3):
                        self.assertLess(top[coordinate] + 7, first[coordinate])
                        self.assertLess(first[coordinate] + 7, second[coordinate])
                        self.assertLess(second[coordinate] + 7, bottom[coordinate])

    def test_diagonal_caps_and_crossed_rows_keep_their_own_endpoints(self):
        with self.subTest(font='Noto Sans JP'), TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyph = generate(font, '影', 400)['glyphs']['影']
            tip_x, tip_y = glyph['strokes'][14][2:]
            self.assertGreater(tip_x, 134)
            self.assertGreater(tip_y, 184)
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                if name == 'YuGothic-Regular':
                    rows = generate(font, '囓', None)['glyphs']['囓']['strokes'][3:6]
                    self.assertLess(abs(rows[1][2] - rows[0][2]), 4)
                    self.assertLess(rows[0][3], rows[1][3])
                    self.assertLess(rows[1][3], rows[2][3])
                else:
                    glyph = generate(font, '艷', None)['glyphs']['艷']
                    for start in (1, 5):
                        for x0, y0, x1, y1 in glyph['strokes'][start:start + 3]:
                            self.assertGreater(x1 - x0, 10)
                            self.assertLess(abs(y0 - y1), 1.5)
                    self.assertEqual(len(set(np.ravel(glyph['radii']))), 1)

    def test_claw_diagonals_stay_on_their_own_strokes(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyph = generate(font, '湲', 400)['glyphs']['湲']
        with self.subTest(face='Noto Sans JP'):
            self.assertEqual(glyph['strokes'][3][2:], glyph['strokes'][4][:2])
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                face = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(face, '爵稱', None)['glyphs']
                for x0, y0, x1, y1 in glyphs['爵']['strokes'][1:3]:
                    self.assertGreater(x1 - x0, 3)
                    self.assertGreater(y1 - y0, 8)
                    self.assertLessEqual(y1, glyphs['爵']['strokes'][4][1] + 2)
                top, sweep = glyphs['稱']['strokes'][5:7]
                self.assertEqual(top[2:], sweep[:2])
                self.assertGreater(sweep[0] - sweep[2], 8)
                self.assertLess(sweep[3], glyphs['稱']['strokes'][7][3] + 20)

    def test_kana_and_component_reviews_without_warning_requirement(self):
        cases = {
            'YuGothic-Regular': [('ご', 4, 1, [179.66, 70.6]), ('秋', 3, 0, [81.04, 60.68])],
            'HiraKakuProN-W3': [('ぷ', 3, 0, [52.86, 172.37]), ('針', 3, 0, [66.48, 91.36])],
        }
        for path, name in installed_test_fonts():
            examples = cases[name]
            with TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                text = ''.join(c for c, *_ in examples) + ('鄲' if name == 'YuGothic-Regular' else '')
                glyphs = generate(font, text, None)['glyphs']
            for c, stroke, side, expected in examples:
                with self.subTest(font=name, character=c):
                    self.assertEqual(glyphs[c]['strokes'][stroke-1][2*side:2*side+2], expected)
            if name == 'YuGothic-Regular':
                thin = glyphs['鄲']
                self.assertEqual(set(np.ravel(thin['radii'])), {3.38})
                self.assertEqual(thin['strokes'][10], [50.95, 160.0, 133.22, 160.0])

    def test_reviewed_endpoints_on_neighboring_strokes(self):
        cases = {
            'YuGothic-Regular': ('紙', 1, 1, [73.08, 99.78]),
            'HiraKakuProN-W3': ('定', 5, 1, [121.94, 180.12]),
        }
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Local Japanese font collections unavailable')
        for path, name in fonts:
            c, number, side, expected = cases[name]
            with self.subTest(font=name, character=c), TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                glyph = generate(font, c, None)['glyphs'][c]
                self.assertEqual(glyph['strokes'][number - 1][2*side:2*side+2], expected)

    def test_ka_hook_and_ketsu_stem_follow_the_selected_face(self):
        def check_face(font, weight, hook, joined):
            glyphs = generate(font, '彁吹', weight)['glyphs']
            self.assertEqual(glyphs['彁']['strokes'][7][2:], hook)
            strokes = glyphs['吹']['strokes']
            gap = strokes[5][1] - strokes[4][1]
            if joined:
                self.assertLess(abs(gap), 1)
            else:
                self.assertGreater(gap, 8)

        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            check_face(font, 400, [157.9, 107.15], True)
        hooks = {'YuGothic-Regular': [156.8, 107.6], 'HiraKakuProN-W3': [158.1, 107.5]}
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                check_face(font, None, hooks[name], False)

    def test_exposed_hooks_and_top_of_sun_component(self):
        with TTFont(HERE.parent/'assets/NotoSansJP-VF.ttf') as font:
            glyph = generate(font, '葫', 400)['glyphs']['葫']
            self.assertEqual(glyph['strokes'][9][2:], [159.44, 189.87])
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                face = next(font for font in collection.fonts if font['name'].getDebugName(6) == name)
                glyphs = generate(face, '鷯繃', None)['glyphs']
                box = glyphs['鷯']['strokes'][5:9]
                self.assertEqual(box[0][:2], box[1][:2])
                self.assertLess(box[0][1] + 12, box[2][1])
                hook = glyphs['繃']['strokes'][14]
                expected = [174.63, 187.81] if name == 'YuGothic-Regular' else [170.32, 187.65]
                self.assertEqual(hook[2:], expected)

    def test_verified_junctions_on_installed_faces(self):
        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                face = next(font for font in collection.fonts if font['name'].getDebugName(6) == name)
                if name == 'HiraKakuProN-W3':
                    glyph = generate(face, '依', None)['glyphs']['依']
                    self.assertEqual(glyph['strokes'][4][:2], [131.75, 79.0])
                    self.assertNotIn({'kind': 'nearby-endpoints', 'strokes': [3, 8]},
                                     glyph.get('reviewWarnings', []))
                else:
                    glyph = generate(face, '跡', None)['glyphs']['跡']
                    self.assertEqual(glyph['strokes'][3][2:], [78.74, 173.42])

    def test_clothing_radical_stem_and_short_diagonals(self):
        def check(font, weight, text):
            glyphs = generate(font, text, weight)['glyphs']
            for character in text:
                head, _, stem, short, branch = glyphs[character]['strokes'][:5]
                self.assertAlmostEqual(stem[0], stem[2], delta=1)
                self.assertGreater(stem[1] - head[3], 25)
                self.assertGreater(short[0] - short[2], 5)
                self.assertGreater(short[3] - short[1], 7)
                self.assertGreater(branch[2] - branch[0], 9)
                self.assertGreater(branch[3] - branch[1], 12)
            return glyphs

        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            result = check(font, 400, '初袖')
        catalog = load_catalog(HERE / 'combined.json')['glyphs']
        for c in '初袖':
            self.assertEqual(result[c]['strokes'][2][:2], catalog[c]['strokes'][2][:2])
        for path, name in installed_test_fonts():
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                result = check(font, None, '初褓襁')
                if name == 'HiraKakuProN-W3':
                    self.assertEqual(result['褓']['strokes'][3][:2], [88.55, 113.13])
                    self.assertEqual({r for pair in result['褓']['radii'] for r in pair}, {3.94})

    def test_hiragino_mouth_closing_bar_and_foot_stem(self):
        found = False
        for path, name in installed_test_fonts():
            if name != 'HiraKakuProN-W3':
                continue
            found = True
            with TTCollection(path) as collection:
                face = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(face, '橘鷸蹂路', None)['glyphs']
            for char, n in [('橘', 16), ('鷸', 12)]:
                with self.subTest(char=char):
                    strokes = glyphs[char]['strokes']
                    left, bottom = strokes[n-3], strokes[n-1]
                    self.assertAlmostEqual(bottom[1], bottom[3], delta=1)
                    self.assertGreater(left[3] - bottom[1], 4)
            for char in '蹂路':
                with self.subTest(char=char):
                    stem, short_bar, left_stem, base = glyphs[char]['strokes'][3:7]
                    self.assertGreater(stem[3] - short_bar[1], 20)
                    for x, y in [stem[2:], left_stem[2:]]:
                        base_y = np.interp(x, base[::2], base[1::2])
                        self.assertAlmostEqual(y, base_y, delta=3)
        if not found:
            self.skipTest('Hiragino Kaku Gothic ProN W3 is unavailable')

    def test_noto_inner_branch_finishes_inside_frame(self):
        catalog = load_catalog(HERE / 'combined.json')['glyphs']
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '裔譎檠', 400)['glyphs']
        for char, number, tip in [('裔', 9, [76.41, 150.54]), ('譎', 15, [123.94, 144.78]),
                                  ('檠', 7, [87.5, 117.75])]:
            with self.subTest(char=char):
                self.assertEqual(generated[char]['strokes'][number-1][2:], tip)
                self.assertEqual(catalog[char]['strokes'][number-1][2:], tip)

    def test_noto_raku_white_slant_meets_top_bar(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, '楽', 400)['glyphs']
        for glyph in (generated['楽'], load_catalog(HERE / 'combined.json')['glyphs']['楽']):
            slant, shaft = glyph['strokes'][:2]
            self.assertGreater(slant[2] - shaft[0], 12)

    def test_running_stem_and_sweep_use_separate_junctions(self):
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Yu Gothic and Hiragino Kaku Gothic are unavailable')
        for path, name in fonts:
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                stem, bar, left, sweep = generate(font, '超', None)['glyphs']['超']['strokes'][3:7]
                self.assertGreater(stem[3] - bar[1], 25)
                self.assertLess(abs(sweep[0] - left[0]), 6)
                self.assertGreater(stem[2] - sweep[0], 15)

    def test_yu_short_tailed_bird_spans_all_four_rows(self):
        for path, name in installed_test_fonts():
            if name == 'YuGothic-Regular':
                with TTCollection(path) as collection:
                    font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                    strokes = generate(font, '進', None)['glyphs']['進']['strokes']
                self.assertAlmostEqual(strokes[4][3], strokes[7][1], delta=1.5)
                return
        self.skipTest('Yu Gothic Regular is unavailable')

    def test_hiragino_component_endpoints(self):
        for path, name in installed_test_fonts():
            if name != 'HiraKakuProN-W3':
                continue
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '跿蕗粨奪', None)['glyphs']
            stem, short_bar = glyphs['跿']['strokes'][10:12]
            with self.subTest(char='跿'):
                self.assertGreater(stem[3] - short_bar[1], 20)
            branch = glyphs['蕗']['strokes'][12]
            left_box = glyphs['蕗']['strokes'][4]
            with self.subTest(char='蕗'):
                self.assertGreater(branch[0] - left_box[2], 15)
            upper, slant, _, lower = glyphs['粨']['strokes'][6:10]
            with self.subTest(char='粨'):
                self.assertAlmostEqual(slant[1], upper[3], delta=1)
                self.assertAlmostEqual(slant[3], lower[1], delta=1)
                self.assertGreater(slant[0] - slant[2], 4)
            left, _, _, central, middle = glyphs['奪']['strokes'][4:9]
            with self.subTest(char='奪'):
                self.assertAlmostEqual(middle[0], left[2], delta=1)
                self.assertGreater(central[2] - middle[0], 20)
            return
        self.skipTest('Hiragino Kaku Gothic ProN W3 is unavailable')

    def test_yu_white_cap_and_running_stem(self):
        for path, name in installed_test_fonts():
            if name != 'YuGothic-Regular':
                continue
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '擽跿集', None)['glyphs']
            slant, upright = glyphs['擽']['strokes'][3:5]
            self.assertGreater(slant[2] - upright[0], 6)
            stem, bar = glyphs['跿']['strokes'][10:12]
            self.assertGreater(stem[3] - bar[1], 20)
            upright, _, top = glyphs['集']['strokes'][1:4]
            self.assertAlmostEqual(upright[0], upright[2], delta=1)
            np.testing.assert_allclose(upright[:2], top[:2], atol=1)
            return
        self.skipTest('Yu Gothic Regular is unavailable')

    def test_yu_foot_and_split_tree_junctions(self):
        for path, name in installed_test_fonts():
            if name != 'YuGothic-Regular':
                continue
            with TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '足欄鷺', None)['glyphs']
            stem, short_bar, _, sweep = glyphs['足']['strokes'][3:]
            self.assertGreater(stem[3] - short_bar[1], 30)
            self.assertGreater(stem[2] - sweep[0], 30)
            left, right = glyphs['欄']['strokes'][18:20]
            self.assertEqual(left[:2], right[:2])
            strokes = glyphs['鷺']['strokes']
            self.assertGreater(strokes[6][2] - strokes[3][2], 15)
            return
        self.skipTest('Yu Gothic Regular is unavailable')

    def test_hoko_slants_and_neighboring_rei(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            first = generate(font, '矛霧', 400)['glyphs']
        catalog = load_catalog(HERE / 'combined.json')['glyphs']
        for char, index in [('矛', 2), ('霧', 10)]:
            stroke = first[char]['strokes'][index]
            self.assertEqual(stroke, catalog[char]['strokes'][index])
            self.assertGreater(stroke[3] - stroke[1], 15)

        for path, name in installed_test_fonts():
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(font, '務矜', None)['glyphs']
                first, dot, bar, stem, branch = glyphs['務']['strokes'][:5]
                self.assertLess(first[3], dot[3])
                self.assertLess(dot[3], bar[1] - 3)
                for start in (stem, branch):
                    self.assertAlmostEqual(start[1], bar[1], delta=1)
                strokes = glyphs['矜']['strokes']
                spear, roof, horizontal = strokes[2], strokes[5], strokes[7]
                self.assertLess(spear[2] + 10, roof[2])
                self.assertLess(roof[2] + 10, horizontal[0])

    def assert_printed_rei(self, glyph):
        hook, upright = glyph['strokes'][3:5]
        self.assertAlmostEqual(upright[0], upright[2], delta=1)
        self.assertAlmostEqual(upright[1], hook[1], delta=1)
        self.assertGreater(hook[2], upright[0] + 10)
        self.assertGreater(upright[3], hook[3] + 12)

    def test_noto_ryo_uses_printed_hook_and_upright(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyph = generate(font, '領', 400)['glyphs']['領']
        self.assert_printed_rei(glyph)
        published = load_catalog(HERE / 'combined.json')['glyphs']['領']
        self.assertEqual(glyph['strokes'][3:5], published['strokes'][3:5])

    def test_reviewed_eye_rows_page_head_and_ai_dots(self):
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Local Japanese font collections unavailable')
        for path, name in fonts:
            with self.subTest(font=name), TTCollection(path) as collection:
                face = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyphs = generate(face, '夐領愛', None)['glyphs']
                upper = np.array(glyphs['夐']['strokes'])
                self.assertLess(upper[1, 1], upper[2, 1] - 10)
                np.testing.assert_allclose(upper[1, 2:], upper[4, :2], atol=.1)
                self.assert_printed_rei(glyphs['領'])
                eye = upper[8:11]
                self.assertTrue(np.all(np.diff(eye[:, [1, 3]], axis=0) > 8))
                end = glyphs['領']['strokes'][6][2:]
                expected = [144.14, 81.12] if name == 'YuGothic-Regular' else [145.86, 79.75]
                np.testing.assert_allclose(end, expected, atol=.05)
                middle_dot = glyphs['愛']['strokes'][2]
                roof_y = glyphs['愛']['strokes'][5][1]
                self.assertLess(middle_dot[1], roof_y - 8)
                self.assertLessEqual(middle_dot[3], roof_y + 1)

    def test_kai_roof_and_lower_contact(self):
        contacts = {'YuGothic-Regular': [163.02, 176.25],
                    'HiraKakuProN-W3': [164.84, 173.98]}
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Local Japanese font collections unavailable')
        for path, name in fonts:
            with self.subTest(font=name), TTCollection(path) as collection:
                face = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
                glyph = generate(face, '会', None)['glyphs']['会']
                strokes = np.asarray(glyph['strokes'])
                np.testing.assert_array_equal(strokes[0, :2], strokes[1, :2])
                np.testing.assert_allclose(strokes[4, 2:], contacts[name], atol=.05)
                if name == 'HiraKakuProN-W3':
                    np.testing.assert_allclose(strokes[4, :2], [106.90, 132.51], atol=.05)

    def test_yu_gothic_short_dots_and_their_neighbors(self):
        for path, name in installed_test_fonts():
            if name == 'YuGothic-Regular':
                break
        else:
            self.skipTest('Local Yu Gothic Regular unavailable')
        with TTCollection(path) as collection:
            font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
            glyphs = generate(font, '潟媛', None)['glyphs']
        kata = glyphs['潟']
        self.assertTrue(all(pair == [2.91, 2.91] for pair in kata['radii']))
        self.assertEqual(kata['strokes'][14][:2], [160.09, 144.76])
        self.assertEqual(kata['strokes'][3][2:], kata['strokes'][4][:2])
        self.assertLess(kata['strokes'][4][1]+15, kata['strokes'][5][1])
        hime = glyphs['媛']['strokes']
        self.assertEqual(hime[5][:2], [140.95, 70.63])
        self.assertAlmostEqual(hime[6][3], hime[7][1], delta=.5)
        self.assertAlmostEqual(hime[9][1], hime[7][1], delta=.5)
        self.assertEqual(hime[10][:2], hime[11][:2])

    def test_hiragino_exposed_ends_and_close_contact(self):
        for path, name in installed_test_fonts():
            if name == 'HiraKakuProN-W3':
                break
        else:
            self.skipTest('Local Hiragino Kaku Gothic ProN W3 unavailable')
        with TTCollection(path) as collection:
            font = next(f for f in collection.fonts if f['name'].getDebugName(6) == name)
            glyphs = generate(font, '接気餐鬱', None)['glyphs']
        self.assertEqual(glyphs['接']['strokes'][9][2:], [91.34, 188.4])
        self.assertEqual(glyphs['気']['strokes'][0][2:], [51.07, 96.38])
        self.assertEqual(glyphs['餐']['strokes'][5][2:], [138.08, 90.74])
        self.assertEqual(glyphs['鬱']['strokes'][14][2:], [50.63, 127.56])
        self.assertEqual(glyphs['鬱']['strokes'][15][2:], [186.32, 127.56])

    def test_reviewed_gothic_endpoints(self):
        examples = {'YuGothic-Regular': ('観', 3, [49.02, 88.12]),
                    'HiraKakuProN-W3': ('神', 1, [78.43, 49.0])}
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Local Japanese font collections unavailable')
        for path, name in fonts:
            character, number, expected = examples[name]
            with self.subTest(font=name), TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                glyph = generate(font, character, None)['glyphs'][character]
                self.assertEqual(glyph['strokes'][number-1][:2], expected)
                if character == '神':
                    self.assertEqual(glyph['strokes'][0][2:], [79.16, 77.62])
                    self.assertGreater(glyph['strokes'][2][1], 110)
                    self.assertGreater(glyph['strokes'][3][1], 110)

    def test_cli_replays_jis_stroke_and_component_reviews_in_order(self):
        expected = load_catalog(HERE / 'combined.json')['glyphs']
        strokes = {'葦': [9, 10], '譬': [14], '覊': [12, 13, 14, 19, 20],
                   '倆': [8, 10], '敦': [12]}
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            generated = generate(font, ''.join(strokes), 400)['glyphs']
        for character, numbers in strokes.items():
            with self.subTest(character=character):
                for number in numbers:
                    self.assertEqual(generated[character]['strokes'][number-1],
                                     expected[character]['strokes'][number-1])
        self.assertEqual(generated['倆']['radii'], expected['倆']['radii'])

    def test_noto_car_repairs_match_published_coordinates(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            glyphs = generate(font, '輝揮輩筆', 400)['glyphs']
        catalog = load_catalog(HERE/'combined.json')['glyphs']
        for c, span in [('輝',slice(8,15)), ('揮',slice(5,12)), ('輩',slice(8,15)), ('筆',slice(0,6))]:
            self.assertEqual(glyphs[c]['strokes'][span], catalog[c]['strokes'][span], c)

    def test_car_rows_and_bamboo_crown_on_installed_fonts(self):
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Yu Gothic Regular and Hiragino Kaku Gothic ProN W3 are unavailable')
        for path, name in fonts:
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                glyphs = generate(font, '輝筆', None)['glyphs']
                car = np.array(glyphs['輝']['strokes'][8:15])
                self.assertGreater(np.min(np.diff(car[[0,1,3,4,5],1])), 12)
                np.testing.assert_allclose(car[1,2:], car[4,:2], atol=1)
                np.testing.assert_allclose(car[2,2:], car[4,2:], atol=1)
                self.assertGreater(car[4,2]-car[4,0], 50)
                bar, tip = glyphs['筆']['strokes'][4:6]
                self.assertLess(abs(tip[1] - np.mean(bar[1::2])), 2)
                self.assertTrue(bar[0]+5 < tip[0] < bar[2]-5)
                self.assertTrue(5 < tip[2]-tip[0] < 15)
                self.assertTrue(10 < tip[3]-tip[1] < 23)
                self.assertFalse(glyphs['輝'].get('reviewWarnings'))
                self.assertFalse(glyphs['筆'].get('reviewWarnings'))

    def test_wide_slanted_cap_in_variable_font(self):
        with TTFont(HERE.parent / 'assets/NotoSansJP-VF.ttf') as font:
            strokes = generate(font, '養', 700)['glyphs']['養']['strokes']
        # A cap can start off-center in a bold stroke. Its first dot must
        # still reach the top bar rather than collapsing onto its starting cap.
        first, second, bar = strokes[:3]
        self.assertGreater(first[2]-first[0], 6)
        self.assertGreater(second[0]-second[2], 6)
        for y in (first[3], second[3]):
            self.assertAlmostEqual(y, np.mean(bar[1::2]), delta=1)

    def test_shared_fold_roof_and_short_diagonals(self):
        fonts = list(installed_test_fonts())
        if not fonts:
            self.skipTest('Yu Gothic Regular and Hiragino Kaku Gothic ProN W3 are unavailable')
        for path, name in fonts:
            with self.subTest(face=name), TTCollection(path) as collection:
                font = next(face for face in collection.fonts if face['name'].getDebugName(6) == name)
                glyphs = generate(font, '郎阻字養', None)['glyphs']
                for c, first in [('郎', 6), ('阻', 0)]:
                    a, b, stem = glyphs[c]['strokes'][first:first+3]
                    self.assertEqual(a[2:], b[:2])
                    self.assertGreater(a[2], max(stem[0],stem[2])+8)
                    self.assertLess(a[3]+12, b[3])
                left, right = glyphs['字']['strokes'][1:3]
                self.assertGreater(right[3]-right[1], .55*(left[3]-left[1]))
                a, b, bar = glyphs['養']['strokes'][:3]
                self.assertGreater(a[2]-a[0], 4)
                self.assertGreater(b[0]-b[2], 4)
                self.assertGreater(b[2]-a[2], 12)
                for y in (a[3], b[3]):
                    self.assertAlmostEqual(y, np.mean(bar[1::2]), delta=1)
