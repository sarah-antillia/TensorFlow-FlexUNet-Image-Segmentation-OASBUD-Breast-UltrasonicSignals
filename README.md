<h2>TensorFlow-FlexUNet-Image-Segmentation-OASBUD-Breast-UltrasonicSignals (2026/05/22)</h2>
Sarah T. Arai<br>
Software Laboratory antillia.com<br><br>
This is the second experiment of Image Segmentation for <b>OASBUD-Breast-UltrasonicSignals (Benign and Malignant)</b> based on 
our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>), and a 512x512 pixels PNG
 <a href="https://drive.google.com/file/d/1Lse0d_8ZB29jkauyInxmjxG3fVYc0ckR/view?usp=sharing">
Augmented-OASBUD-Breast-UltrasonicSignals-ImageMask-Dataset.zip</a> (<a href="https://creativecommons.org/licenses/by-nc/4.0/legalcode">Creative Commons Attribution Non Commercial 4.0 International</a>
) with colorized masks, which was derived by us from <br><br>
<a href="https://zenodo.org/records/545928/files/OASBUD.mat?download=1"><b>OASBUD.mat</b> </a> in 
<a href="https://zenodo.org/records/545928">
<b>Open access database of raw ultrasonic signals acquired from malignant and benign breast lesions
</b>
</a>.
<br><br>
On the first experiment, please refer to <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-OASBUD-Breast-Ultrasound">
TensorFlow-FlexUNet-Image-Segmentation-OASBUD-Breast-Ultrasound
</a>.
<br><br>
<hr>
<b>Actual Image Segmentation for OASBUD-Breast-UltrasonicSignals Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to 
the ground truth masks.
<br><br>
<b>class-color-map = {Benign:green, Malignant:red}</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1001_0.3_0.3_Benign_10009_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1001_0.3_0.3_Benign_10009_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1001_0.3_0.3_Benign_10009_1.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1001_0.3_0.3_Malignant_10098_2.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1001_0.3_0.3_Malignant_10098_2.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1001_0.3_0.3_Malignant_10098_2.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1002_0.3_0.3_Malignant_10004_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1002_0.3_0.3_Malignant_10004_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1002_0.3_0.3_Malignant_10004_1.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was taken from <br><br>
<a href="https://zenodo.org/records/545928/files/OASBUD.mat?download=1"><b>OASBUD.mat</b> </a> in 
<a href="https://zenodo.org/records/545928">
<b>Open access database of raw ultrasonic signals acquired from malignant and benign breast lesions
</b>
</a>.
<br><br>
The dataset presented in: H. Piotrzkowska-Wróblewska, K. Dobruch-Sobczak, M. Byra, A. Nowicki,<br>
 "Open access database of raw ultrasonic signals acquired from malignant and benign breast lesions",<br>
 Medical Physics, http://dx.doi.org/10.1002/mp.12538. <br>
<br>
<b>Citation</b><br>
Hanna Piotrzkowska-Wróblewska, Katarzyna Dobruch-Sobczak, Michał Byra, & Andrzej Nowicki. (2017). <br>
Open access database of raw ultrasonic signals acquired from malignant and benign breast lesions [Data set].<br> 
In Medical Physics. Zenodo.<br>
<a href="https://doi.org/10.5281/zenodo.545928">https://doi.org/10.5281/zenodo.545928</a>
</pre>
<br><br>
<b>License</b><br>
<a href="https://creativecommons.org/licenses/by-nc/4.0/legalcode">Creative Commons Attribution Non Commercial 4.0 International</a>
<br>
<br>
<h3>
2 OASBUD-Breast-UltrasonicSignals ImageMask Dataset
</h3>
<h3>2.1 OASBUD-Breast-UltrasonicSignals ImageMask Dataset</h3>
 If you would like to train this OASBUD-Breast-UltrasonicSignals Segmentation model by yourself,
 please download the dataset from the google drive  
 <a href="https://drive.google.com/file/d/1Lse0d_8ZB29jkauyInxmjxG3fVYc0ckR/view?usp=sharing">
Augmented-OASBUD-Breast-UltrasonicSignals-ImageMask-Dataset.zip</a> (<a href="https://creativecommons.org/licenses/by-nc/4.0/legalcode">Creative Commons Attribution Non Commercial 4.0 International</a>
), expand the downloaded ImageMaskDataset and put it under <b>./dataset</b> folder to be
<br>
<pre>
./dataset
└─OASBUD-Breast-UltrasonicSignals
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>OASBUD-Breast-UltrasonicSignals Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/OASBUD-Breast-UltrasonicSignals_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is not so large to use for the
 training set of our segmentation model.
<br>
<br>
<h3>2.2 Derivation of OASBUD-Breast-UltrasonicSignals ImageMask Dataset</h3>
<b>Step 1</b><br>
We generated a 512x512 pixels downscaled PNG master <a href="./generator/OASBUD-512x512-PNG-ImageMask-Dataset">
OASBUD-512x512-PNG-ImageMask-Dataset</b></a> with colorized masks <b>(Benign:green, Malignant:red) </b> 
from the <b>OASBUD.mat</b> by using a simple Python script <a href="./generator/OASBUDImageMaskDatasetGenerator.py">
OASBUDImageMaskDatasetGenerator.py</a>. 
<br><br>
<b>Step 2</b><br>
Since the master dataset consists of only 200 pairs of images and colorized masks, which is not enough to train our 
segmentation model,
we generated the <b>
Augmented-OASBUD-Breast-UltrasonicSignals-ImageMask-Dataset</b>  from the master one 
by using the following image deformation tools:<br>
<a href="https://github.com/sarah-antillia/Image-Deformation-Tool">Image-Deformation-Tool</a><br>
<a href="https://github.com/sarah-antillia/Image-Distortion-Tool">Image-Distortion-Tool</a> <br>
<a href="https://github.com/sarah-antillia/Barrel-Image-Distortion-Tool">Barrel-Image-Distortion-Tool</a> <br>
<br>
<h3>2.3 Train Sample Images and Masks</h3>
<b>Train sample images</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train sample masks</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained OASBUD-Breast-UltrasonicSignals TensorFlowFlexUNet Model by using the 
<a href="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters = 16 </b> and large <b>base_kernels = (11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large <b>num_layers = 8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 3
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specifed rgb color map dict for OASBUD-Breast-UltrasonicSignals 1+2 classes.<br>
<pre>
[mask]
mask_datatyoe    = "categorized"
mask_file_format = ".png"
;OASBUD-Breast-UltrasonicSignalsrgb color map dict for 1+2 classes.
;                      Benign:green,  Malignant:red
rgb_map = {(0,0,0):0, (0, 255, 0):1, (255,0,0):2, }
</pre>
<b>Infer section</b><br>
<pre>
[infer] 
images_dir    = "./mini_test/images/"
output_dir    = "./mini_test_output/"
</pre>
<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>
By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder specfied in <b>infer</b> section. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
As shown below, early in the model training, the predicted masks from our UNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. <b>Il faut de la patience.</b><br>
<br>
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 23,24,25)</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>

<b>Epoch_change_inference output at ending (epoch 48,49,50)</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>

In this experiment, the training process was terminated at epoch 50.<br><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/train_console_output_at_epoch50.png" width="1024" height="auto"><br>
<br>

<a href="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals</b> folder,
and run the following bat file to evaluate TensorFlowUNet model for OASBUD-Breast-UltrasonicSignals.<br>
<pre>
>./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer_aug.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/evaluate_console_output_at_epoch50.png" width="1024" height="auto">
<br><br>Image-Segmentation-OASBUD-Breast-UltrasonicSignals

<a href="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this <b>OASBUD-Breast-UltrasonicSignals/test</b> was very low and dice_coef_multiclass very high as shown below.
<br>
<pre>
categorical_crossentropy,0.0101
dice_coef_multiclass,0.9949
</pre>
<br>
<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowUNet model for OASBUD-Breast-UltrasonicSignals.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer_aug.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks of OASBUD-Breast-UltrasonicSignals Images of 512x512 pixels </b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar 
to the ground truth masks.
<br><br>
<b>class-color-map = {Benign:green, Malignant:red}</b>
<br><br>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1001_0.3_0.3_Benign_10041_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1001_0.3_0.3_Benign_10041_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1001_0.3_0.3_Benign_10041_1.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1001_0.3_0.3_Benign_10043_2.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1001_0.3_0.3_Benign_10043_2.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1001_0.3_0.3_Benign_10043_2.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1002_0.3_0.3_Benign_10059_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1002_0.3_0.3_Benign_10059_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1002_0.3_0.3_Benign_10059_1.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1001_0.3_0.3_Malignant_10018_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1001_0.3_0.3_Malignant_10018_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1001_0.3_0.3_Malignant_10018_1.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1001_0.3_0.3_Malignant_10078_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1001_0.3_0.3_Malignant_10078_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1001_0.3_0.3_Malignant_10078_1.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/images/barrdistorted_1002_0.3_0.3_Malignant_10006_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test/masks/barrdistorted_1002_0.3_0.3_Malignant_10006_1.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/OASBUD-Breast-UltrasonicSignals/mini_test_output/barrdistorted_1002_0.3_0.3_Malignant_10006_1.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. Automatic joint segmentation and classification of breast ultrasound images<br>
 via multi-task learning with object contextual attention</b><br>
Yaling Lu, Fengyuan Sun, Jingyu Wang, Kai Yu<br>
<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12011763/">https://pmc.ncbi.nlm.nih.gov/articles/PMC12011763/</a>
<br><br>
<b>2. TensorFlow-FlexUNet-Image-Segmentation-OASBUD-Breast-Ultrasound</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-OASBUD-Breast-Ultrasound">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-OASBUD-Breast-Ultrasound
</a>
<br><br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Breast-UltrasonicSignals-Images</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-UltrasonicSignals-Images">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-UltrasonicSignals-Images</a>
<br><br>
<b>4. TensorFlow-FlexUNet-Image-Segmentation-Breast-Lesions-USG</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-Lesions-USG">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-Lesions-USG</a>
<br><br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model</a>
<br><br>

