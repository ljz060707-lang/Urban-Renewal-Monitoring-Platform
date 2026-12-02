import numpy as np
from urban_monitor.submeter.facade_refinement import ensemble_tiles


class PixelModel:
    def facade_batch(self,tiles):
        return np.stack([t[:,:,0]/255. for t in tiles]).astype('float32')


def test_flip_inverse_preserves_asymmetric_pixel_coordinates():
    tile=np.zeros((512,512,3),np.uint8)
    tile[10:22,70:81,0]=255
    tile[410:444,14:87,0]=127
    second=np.flip(tile,(0,1)).copy()
    result=ensemble_tiles(PixelModel(),[tile,second])
    for original,output in zip([tile,second],result):
        np.testing.assert_allclose(output[0],original[:,:,0]/255.,rtol=1e-6)
        assert not output[1].any()
