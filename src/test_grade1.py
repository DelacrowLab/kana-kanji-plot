import unittest
import numpy as np
from precompute import HERE, read_json


class GradeOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = read_json(HERE/'combined.json')
        cls.glyphs = cls.table['glyphs']

    def test_preserves_kana_and_has_every_reference_stroke(self):
        kana = read_json(HERE/'glyphs.json')
        for c,g in kana['glyphs'].items():
            self.assertEqual(self.glyphs[c],g)
        refs=read_json(HERE/'grade1-source.json')
        self.assertEqual(refs['order'],self.table['groups']['grade1'])
        self.assertEqual(len(set(refs['order'])),80)
        self.assertEqual(sum(map(len,refs['characters'].values())),400)
        for c,strokes in refs['characters'].items():
            self.assertEqual(len(self.glyphs[c]['strokes']),len(strokes))
            self.assertEqual(np.array(self.glyphs[c]['radii']).shape,(len(strokes),2))

    def test_crossing_is_not_an_endpoint(self):
        h,v=np.array(self.glyphs['十']['strokes'])
        self.assertGreater(h[2]-h[0],120)
        self.assertGreater(v[3]-v[1],120)
        self.assertLess(abs(h[3]-h[1])+abs(v[2]-v[0]),2)

    def test_enclosure_and_closing_bar(self):
        left,turn,middle,bottom=np.array(self.glyphs['日']['strokes'])
        self.assertLess(np.linalg.norm(left[:2]-turn[:2]),6)
        self.assertGreater(turn[2]-turn[0],80)
        self.assertGreater(turn[3]-turn[1],110)
        self.assertGreater(bottom[1]-middle[1],45)
        self.assertLess(abs(bottom[0]-left[2])+abs(bottom[2]-turn[2]),8)

    def test_native_lead_in_and_full_bar(self):
        for c in '八入':
            x,y,ex,ey=self.glyphs[c]['strokes'][1]
            self.assertLess(x,90)
            self.assertLess(y,65)
            self.assertGreater(ex-x,95)
            self.assertGreater(ey-y,110)
        s=self.glyphs['雨']['strokes'][0]
        self.assertGreater(s[2]-s[0],130)

if __name__=='__main__':
    unittest.main()
