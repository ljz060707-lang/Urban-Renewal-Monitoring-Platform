import numpy as np
from PIL import Image
from urban_monitor.building_foundation_v2.data import WHUBuildingDataset


def test_whu_miniswhite_label_is_decoded_as_visible_white_building(tmp_path):
    image=tmp_path/'image.tif';label=tmp_path/'label.tif'
    Image.fromarray(np.zeros((8,8,3),dtype='uint8')).save(image)
    mask=np.zeros((8,8),dtype='uint8');mask[1:4,2:5]=255
    Image.fromarray(mask).convert('1').save(label,tiffinfo={262:0})
    with Image.open(label) as im:assert im.tag_v2[262]==0
    dataset=WHUBuildingDataset([dict(image_path=str(image),label_path=str(label),sample_id='photometric',split='validation')],image_size=8)
    actual=dataset[0]['mask'].numpy()[0]
    np.testing.assert_array_equal(actual,mask>0)


def test_whu_standard_binary_label_remains_unchanged(tmp_path):
    image=tmp_path/'image.tif';label=tmp_path/'label.tif'
    Image.fromarray(np.zeros((8,8,3),dtype='uint8')).save(image)
    mask=np.zeros((8,8),dtype='uint8');mask[2:6,1:3]=255;Image.fromarray(mask).save(label)
    dataset=WHUBuildingDataset([dict(image_path=str(image),label_path=str(label),sample_id='standard',split='validation')],image_size=8)
    np.testing.assert_array_equal(dataset[0]['mask'].numpy()[0],mask>0)
