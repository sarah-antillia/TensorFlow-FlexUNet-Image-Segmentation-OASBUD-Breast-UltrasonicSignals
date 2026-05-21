# Copyright 2026 antillia.com Toshiyuki Arai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDI66TIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# 2026/05/21 OASBUDImageMaskDatasetGenerator.py

import os
import cv2
import shutil
import scipy.io as sio
from scipy.signal import hilbert
import numpy as np
import traceback

class OASBUDImageMaskDatasetGenerator:

  def __init__(self, resize=512, augmentation=True):
    self.RESIZE    = (resize, resize)
    self.BENIGN    = "Benign"
    self.MALIGNANT = "Malignant"
    self.CLASS_MAP = {0: self.BENIGN, 1:self.MALIGNANT}
    self.COLOR_MAP = {self.BENIGN:(0,255,0), self.MALIGNANT: (255,0,0)}

  def colorize_mask(self, mask, class_name):
    h, w = mask.shape[:2]
    colorized = np.zeros((h, w, 3), dtype=np.uint8) 
    (r, g, b) = self.COLOR_MAP[class_name]
    colorized[np.equal(mask, 1)] = (b, g, r)
    return colorized  
  
  def get_class_name(self, case):
    category = case["class"][0][0]
    return self.CLASS_MAP[category]
   
  def generate(self, oasbud_mat, output_images_dir, output_masks_dir):
    mat_data = sio.loadmat(oasbud_mat)
    print(mat_data.keys() )
    dataset = mat_data['data'][0] 
    (d, ) = dataset.shape
    print(dataset.shape)
    index = 10000
    print(d)

    for i in range(d):
      index += 1
      case = dataset[i]
      class_name = self.get_class_name(case) 
      print(class_name)

      region = 1
      rf1   = case['rf1']  
      mask1 = case['roi1']   
      self.generate_one(index, region, rf1, mask1, class_name, output_images_dir, output_masks_dir)

      region = 2    
      rf2   = case['rf2']  
      mask2 = case['roi2'] 

      self.generate_one(index, region, rf2, mask2, class_name, output_images_dir, output_masks_dir)


  def normalize(self, envelope):
      b_mode = 20 * np.log10(envelope + 1e-6)
      normalized = ((b_mode - b_mode.min()) / (b_mode.max() - b_mode.min()) * 255)
      normalized = normalized.astype(np.uint8)
      return normalized
  
  def generate_one(self, index, region, rf, mask, class_name, output_images_dir, output_masks_dir):      
      envelope = np.abs(hilbert(rf, axis=0))

      image = self.normalize(envelope)
      
      image = cv2.resize(image, self.RESIZE)
      mask  = cv2.resize(mask,  self.RESIZE)
      
      colorized  = self.colorize_mask(mask, class_name)
 
      filename = class_name + "_" + str(index) + "_" + str(region) + ".png"
      out_imagefilepath = os.path.join(output_images_dir, filename)
      out_maskfilepath  = os.path.join(output_masks_dir, filename)

      cv2.imwrite(out_imagefilepath, image)
      print("Saved {}".format(out_imagefilepath))

      cv2.imwrite(out_maskfilepath,  colorized )
      print("Saved {}".format(out_maskfilepath))
      

if __name__ == "__main__":
  try:
    oasbud_mat = "./OASBUD.mat"

    output_dir = "./OASBUD-512x512-PNG-ImageMask-Dataset"
    if os.path.exists(output_dir):
       shutil.rmtree(output_dir)

    os.makedirs(output_dir)

    output_images_dir = os.path.join(output_dir, "images")
    output_masks_dir  = os.path.join(output_dir, "masks")
    os.makedirs(output_images_dir)
    os.makedirs(output_masks_dir)

    generator = OASBUDImageMaskDatasetGenerator(resize=512,)
    generator.generate(oasbud_mat, output_images_dir, output_masks_dir)

  except:
    traceback.print_exc()

   