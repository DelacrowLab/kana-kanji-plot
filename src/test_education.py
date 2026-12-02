import unittest

import numpy as np

from precompute import HERE, read_json


class ElementaryKanjiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_json(HERE/'combined.json')

    def test_every_assigned_stroke_has_two_markers(self):
        reference = read_json(HERE/'education-source.json')
        letters = ''
        for grade,count in enumerate([80,160,200,202,193,191],1):
            group = self.data['groups'][f'grade{grade}']
            self.assertEqual(len(group),count)
            self.assertEqual(group,reference['groups'][f'grade{grade}'])
            letters += group
        self.assertEqual(len(set(letters)),1026)
        strokes = 0
        for c in letters:
            glyph = self.data['glyphs'][c]
            n = len(reference['characters'][c])
            self.assertEqual(np.shape(glyph['strokes']),(n,4),c)
            radii = np.array(glyph['radii'])
            self.assertEqual(radii.shape,(n,2),c)
            self.assertTrue(np.all((radii>0) & (radii<=4)),c)
            strokes += n
        self.assertEqual(strokes,9662)

    def test_four_horizontal_strokes_in_fun(self):
        # Independently observed Noto ink bands on the right side of 隹.
        for stroke,(lo,hi) in zip((7,9,10,11), ((85,94),(102,109),(118,125),(134,142))):
            x,y,ex,ey = self.data['glyphs']['奮']['strokes'][stroke-1]
            self.assertGreater(ex-x,70,stroke)
            self.assertTrue(lo <= y <= hi and lo <= ey <= hi,stroke)

    def test_kokoro_final_mark_stays_on_the_right_hand_stroke(self):
        x,y,ex,ey = self.data['glyphs']['心']['strokes'][3]
        self.assertGreater(ex,x+15)
        self.assertGreater(ey,y+35)
        self.assertGreater(x,150)

    def test_side_radical_splits_at_its_bend(self):
        for c in '険階防':
            first,second=self.data['glyphs'][c]['strokes'][:2]
            self.assertEqual(first[2:],second[:2],c)
            self.assertGreater(first[3],first[1]+22,c)
            self.assertGreater(second[3],second[1]+24,c)

    def test_sho_top_enclosure_closes_at_the_right_wall(self):
        left,top,_,_,bottom=self.data['glyphs']['署']['strokes'][:5]
        self.assertLess(abs(left[2]-bottom[0]),8)
        self.assertLess(abs(top[2]-bottom[2]),8)
