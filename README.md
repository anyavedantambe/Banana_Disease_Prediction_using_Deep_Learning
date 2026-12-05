Banana Disease Prediction Using Deep Learning
This project aims to test a MobileNetV3's capabilities on few-shot learning for banana leaf disease prediction. Bananas are the most exported fruit by volume in the world, and the
fourth most important agricultural commodity in developing countries. Many people around the world depend on bananas for subsistence. In recent years, however, disease has been ravaging banana
crops. I wanted to build a lightweight classifier for farmers to help monitor the emergence of newly spotted diseases. 

I used Python 3.12, and ran training on a T4 GPU in Google CoLab.

I used the following libraries: 
tensorflow>=2.16
numpy
pandas
scikit-learn
pillow
matplotlib

To setup, run the following commands in your terminal:
git clone https://github.com/anyavedantambe/Banana_Disease_Prediction_using_Deep_Learning.git
cd Banana_Disease_Prediction_using_Deep_Learning
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import tensorflow as tf; print('TensorFlow', tf.__version__)"

The one line for macOS and Linux is:
git clone https://github.com/anyavedantambe/Banana_Disease_Prediction_using_Deep_Learning.git && cd Banana_Disease_Prediction_using_Deep_Learning && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

I trained on the following dataset:
https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/LQUWXW

And tested additionally on the following datasets:
https://data.mendeley.com/datasets/9tb7k297ff/1
https://data.mendeley.com/datasets/5nfjzntwd8/2
