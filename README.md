This code is from the paper "Multimodal Machine Learning for Intelligent MOF Design: Adsorption Mechanism Analysis and Visual Prediction." The "dataset" folder contains the MOF data files used for training, the "checkpoints" folder contains the saved model, and the "result" folder contains interpretable adsorption site diagrams for multiple MOF-pollutant combinations. The "MOF_.xlsx" file contains the collected data. To add more data, please follow the format in this folder. To train the model, run "python train_model_improve.py"
## 1. Environmental Setup
### 1.1 Hardware Requirements (Minimum)
- CPU: 8-core Intel/AMD
- Memory: 8GB RAM
- Disk: 10GB free space (for dataset and model checkpoints)

### 1.2 Software Installation
#### Step 1: Clone the repository
```bash
git clone https://github.com/zero0308-all/MOFs_code
cd main
## 2. Create and activate virtual environment
pip install -r requirements.txt
## 3.Run
### 3.1 trian
python train_model_improve.py
#Trained models will be saved in the 'checkpoints' directory.
### 3.2 interprition
#To generate the model's interpretability plots (i.e., MOF adsorption plots shown in Figure 6 of the paper), run
python test_interpri.py.
#Adjust the start/end row numbers in df.iloc[603:612] (Line 499) as required: ensure the rows contain data for the same MOF-pollutant combination, and use row numbers from #Sheet1 of MOF_.xlsx minus one.
If you have any other questions, please send an email to hujianbin@email.ncu.edu.cn or hujianbin0308@gmail.com
