import base64
from pathlib import Path
import struct
import sys
import unittest
from xml.etree import ElementTree as ET

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_reddy_erk_activation import binary_values, circle_y, channel_series, sorted_reporters


class OriginalAssayTests(unittest.TestCase):
    def test_reads_native_precision_and_byte_order(self):
        node=ET.Element('data', precision='32', endian='big', length='2')
        node.text=base64.b64encode(struct.pack('>ff',126.125,430.)).decode()
        self.assertEqual(binary_values(node).tolist(),[126.125,430.])
        node.set('length','8')
        self.assertEqual(binary_values(node).tolist(),[126.125,430.])
        node.set('length','3')
        with self.assertRaises(ValueError): binary_values(node)

    def test_nonmonotonic_tag_order_and_missing_baseline(self):
        ions={'126':2.,'127C':4.,'127N':8.,'128C':16.,'128N':32.,'129C':64.,'129N':128.,'130C':256.,'130N':512.,'131N':1024.}
        self.assertEqual(channel_series(ions),[2.,4.,8.,16.,32.,64.,128.,256.,512.])
        self.assertEqual(channel_series(dict(ions,**{'126':0.}))[0],0.)

    def test_reporters_keep_intensity_when_vendor_peak_blocks_are_unsorted(self):
        measured=sorted_reporters(np.array([127.131081,180.,126.127726,127.124761]),np.array([8.,99.,2.,4.]))
        self.assertEqual([measured[k] for k in ('126','127C','127N')],[2.,8.,4.])
        with self.assertRaises(ValueError):
            sorted_reporters(np.array([126.127726]),np.array([-1.]))

    def test_finds_filled_marker_crossed_by_line(self):
        y,x=np.mgrid[:120,:60]
        mask=((x-26)**2+(y-68)**2<=36) | (x==26)
        self.assertLessEqual(abs(circle_y(mask,26,15,100)-68),.5)
