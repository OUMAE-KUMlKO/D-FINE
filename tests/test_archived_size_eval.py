import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / 'archives/selected_models/size_eval.py'


class ArchivedSizeEvalTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('size_eval', MODULE)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_maxdet_and_iou_selection_ignore_absent_categories(self):
        params = SimpleNamespace(
            areaRngLbl=['all', 'small', 'medium', 'large'],
            areaRng=[[0, 1e10], [0, 1024], [1024, 9216], [9216, 1e10]],
            maxDets=[1, 10, 100], iouThrs=np.linspace(.5, .95, 10))
        ev = SimpleNamespace(params=params)
        self.mod.configure_sizes(ev)
        precision = np.full((10, 101, 2, len(params.areaRng), 4), -1.)
        recall = np.full((10, 2, len(params.areaRng), 4), -1.)
        for area in range(len(params.areaRng)):
            precision[:, :, 0, area, 2] = .4
            precision[:, :, 0, area, 3] = .7
            recall[:, 0, area, :] = [.1, .2, .5, .8]
        vt = params.areaRngLbl.index('aitod_verytiny')
        precision[:, :, 0, vt, 2] = .2
        precision[0, :, 0, vt, 2] = .6
        precision[:, :, :, params.areaRngLbl.index('aitod_medium'), :] = -1
        ev.eval = {'precision': precision, 'recall': recall}
        result = self.mod.extract_metrics(ev)
        self.assertAlmostEqual(result['coco_percent']['AP'], 40.)
        self.assertAlmostEqual(result['coco_percent']['AR100'], 50.)
        self.assertAlmostEqual(result['aitod_maxdets_1500']['AP'], 70.)
        self.assertAlmostEqual(result['aitod_maxdets_100']['APvt'], 24.)
        self.assertAlmostEqual(result['aitod_maxdets_100']['AP50vt'], 60.)
        self.assertIsNone(result['aitod_maxdets_1500']['APm'])

    def test_area_annotation_and_shared_boundaries(self):
        anns = [{'area': a, 'bbox': [0, 0, 1, 1], 'iscrowd': 0}
                for a in [4, 64, 100, 256, 400, 1024, 1600]]
        counts = self.mod.count_size_annotations(anns)
        self.assertEqual(counts, {'verytiny': 2, 'tiny': 3, 'small': 3, 'medium': 2})


if __name__ == '__main__':
    unittest.main()
