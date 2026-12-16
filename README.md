🚀 Predictive Maintenance using Deep Learning
NASA C-MAPSS Turbofan Engine Degradation Dataset
![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
> **Remaining Useful Life (RUL) prediction of turbofan engines with deep learning: an LSTM baseline compared with a Transformer using Multi-Head Attention.**
---
📊 Project Overview
This project predicts the Remaining Useful Life (RUL) of aircraft turbofan engines from sensor time series, using the NASA C-MAPSS dataset (FD001 subset). It compares two deep learning models, an LSTM baseline and a Transformer with multi-head attention, trained on the same features and the same 30-cycle windows. The long-term goal of this kind of model is to plan maintenance before a failure.
🎯 Key Results (validation split, see Limitations)
Metric	LSTM Baseline	Transformer	Difference
Validation MAE, last epoch (50)	17.90 cycles	8.78 cycles	−51 %
Validation MAE, best epoch	17.76 cycles (epoch 48)	7.61 cycles (epoch 40)	−57 %
Parameters	39,073	310,529	×8
Architecture	Recurrent	Attention-based	
Result: on my validation split, the Transformer reduces the mean absolute error by about half compared with the LSTM baseline. Two cautions: the LSTM baseline is under-trained (see Limitations), and the score is optimistic because of how the validation set is built. The next step is an evaluation on the official test set.
---
🔬 Technical Approach
Dataset: NASA C-MAPSS (FD001)
Source: NASA Prognostics Center of Excellence
Engines: 100 turbofan engines run to failure
Sensors: 21 multivariate sensor time series (temperatures, pressures, speeds, flows)
Operational settings: 3 setting columns (FD001 has one operating condition and one fault mode)
Cycles: 128 to 362 cycles per engine until failure
RUL label: last cycle of the engine minus the current cycle
RUL Degradation
![RUL Degradation](Images/RUL%20Degradation%20and%20RUL%20Degradation%20for%20First%205%20Engines.png)
RUL distribution across all engines (left) and RUL curves for the first 5 engines (right). The RUL label decreases linearly by construction (last cycle minus current cycle).
---
Sensor Evolution
![Sensor Evolution](Images/Sensor%20Evolution%20for%20Engine%201%20%28Until%20Failure%29.png)
Evolution of 9 sensors for Engine 1 until failure. Clear degradation trends are visible in sensors 2, 3, 4, 11 (increasing) and sensors 7, 12 (decreasing).
---
Feature Engineering
![Rolling Features](Images/Original%20vs%20Rolling%20Features%20-%20Engine%201.png)
Original sensor readings vs rolling mean (5-cycle window) and rolling standard deviation. Rolling features make the degradation trends easier to see than raw sensor values.
Input Features (37 total):
21 raw sensor readings
16 rolling statistical features (mean & std over a 5-cycle window)
Applied to the 8 sensors showing clear degradation trends
Min-max normalization (0 to 1, scikit-learn `MinMaxScaler`), fitted on the whole training set before the train/validation split
Sliding windows of 30 cycles: each window is a 30 × 37 matrix and the target is the RUL of the cycle right after the window (17,631 windows in total)
The 3 operational settings are not used as inputs; the 8 sensors with rolling features were chosen by visual inspection
---
🧠 Model Architectures
<table>
<tr>
<td width="50%">
1️⃣ LSTM Baseline
Architecture Layers:
Input: 30 cycles × 37 features
LSTM Layer 1: 64 units + Dropout (0.2)
LSTM Layer 2: 32 units + Dropout (0.2)
Dense Layer: 16 units
Output Layer: 1 unit (RUL prediction)
Performance:
Parameters: 39,073
Validation MAE: 17.90 cycles
Known characteristics of LSTMs:
Processes the window step by step
Information from early cycles can fade over long sequences
No built-in view of which cycles drive the prediction
</td>
<td width="50%">
2️⃣ Transformer with Multi-Head Attention
Architecture Layers:
Input: 30 cycles × 37 features
Dense Embedding: 37 → 128 dimensions (no positional encoding)
Transformer Block:
Multi-Head Attention (4 heads, key_dim = 128 per head)
Feed Forward Network
Layer Normalization
Residual Connections
Global Average Pooling
Dense: 64 units
Output: 1 unit (RUL prediction)
Performance:
Parameters: 310,529
Validation MAE: 7.61 cycles
Implementation notes:
No positional encoding: attention followed by global average pooling does not see the order of the 30 cycles; the trend is carried by the rolling features
`training=True` is hard-coded in the Transformer block, so its dropout stays active at validation and prediction time
Known characteristics of Transformers:
Processes all cycles of the window in parallel
Each cycle can attend directly to any other cycle
Attention weights give a partial view of where the model looks
</td>
</tr>
</table>
Both models were trained for 50 epochs with a batch size of 64.
---
📈 Training Performance
LSTM Baseline — Training Curves
![LSTM Training](Images/Model%20Loss%20Over%20Time%20and%20Mean%20Absolute%20Error%20Over%20Time.png)
LSTM training and validation loss/MAE over 50 epochs. The validation MAE stays near 50 cycles for epochs 2 to 9, drops at epoch 10 and ends at 17.90 cycles (best 17.76 at epoch 48). Training and validation errors are close at the end, so the model is still under-trained.
---
Transformer — Training Curves
![Transformer Training](Images/TRansformer%20Model%20Loss%20Over%20Time%20and%20Transformer%20Mean%20Absolute%20Error%20Over%20Time.png)
Transformer training curves. The red dashed line marks the LSTM baseline (17.9 cycles). The Transformer crosses this threshold around epoch 10 and reaches its best validation MAE of 7.61 cycles at epoch 40.
Training Progress:
Epoch 1: val_mae = 28.34 cycles
Epoch 10: val_mae = 17.29 cycles
Epoch 20: val_mae = 9.99 cycles
Epoch 40: val_mae = 7.61 cycles (best)
Epoch 50: val_mae = 8.78 cycles (final)
---
📊 Results
Transformer — True vs Predicted RUL & Error Distribution
![Transformer Results](Images/Transformer%3A%20True%20vs%20Predicted%20RUL%20and%20Transformer%3A%20Error%20Distribution%20%28Mean%3A%20-3.56%20cycles%29.png)
Left: predicted vs true RUL on the validation split; the red dashed line is a perfect prediction. Right: error distribution (mean −3.56 cycles).
Key metrics (validation split):
Mean error: −3.56 cycles (slight underestimation, which is the safer direction for maintenance)
Standard deviation: ~8 cycles
Distribution: centred near zero
---
🧠 Multi-Head Attention (concept)
![Attention Mechanism](Images/Transformer%20Multi-Head%20Attention%20Mechanism%20%28Conceptual%20Illustration%29.png)
Conceptual illustration of multi-head attention. It is not extracted from the trained model: an analysis of the learned attention weights is part of the future work.
---
⚠️ Limitations
LSTM baseline under-trained. Its validation MAE stayed near 50 cycles (about the mean prediction) for the first 9 epochs and was still improving at epoch 50. The comparison with the Transformer is therefore favourable to the Transformer. The −57 % figure compares the best Transformer epoch with the best LSTM epoch; on the last epoch of both models it is −51 %.
Normalization before the split. The `MinMaxScaler` is fitted on all training data before the train/validation split, which leaks a little information.
Transformer design limits. No positional encoding, and dropout kept active at prediction time (`training=True`).
Manual choices not tuned. The 8 sensors, the 5-cycle rolling window and the 30-cycle input window were fixed by hand; the RUL target is not capped.
Optimistic validation score. The validation set is a random 80/20 split of overlapping 30-cycle windows taken from the same engines. Windows from one engine can appear in both training and validation, so information leaks between the two sets and the 7.61-cycle MAE is optimistic.
Not comparable with published results. Published C-MAPSS results are measured on the official test set (`test_FD001` + `RUL_FD001`), usually with RMSE and the NASA scoring function. This project does not use the official test set yet, so its numbers must not be compared with the literature.
One subset only. Results are on FD001 (one operating condition, one fault mode). FD002–FD004 are harder.
Attention is not a full explanation. Attention weights show where the model looks, not why it predicts a given RUL.
No measured speed comparison. Training and inference times of the two models were not benchmarked.
Next steps
Engine-level split: training and validation on different engines.
Evaluation on the official FD001 test set with RMSE and the NASA scoring function.
Add a positional encoding and remove `training=True` from the Transformer block.
Train the LSTM baseline longer or tune it (learning rate, early stopping) for a fairer comparison.
Fit the scaler on the training engines only.
Analysis of the learned attention weights.
---
🏭 Possible Application
A model like this could be used in a monitoring loop. This is a sketch, not a deployed system:
```python
# Sketch of an inference loop (not deployed)
while True:
    sensor_readings = read_sensors()        # Read 21 sensors
    features = preprocess(sensor_readings)  # Rolling features + 30-cycle window
    rul = transformer_model.predict(features)

    if rul < 50:
        alert("Schedule maintenance within 50 cycles")
    if rul < 10:
        alert("URGENT: engine close to end of life")
```
Predictive maintenance of this kind is studied for aircraft engines, industrial machinery, trains, wind turbines and batteries.
---
🔮 Future Work
Evaluation
[ ] Engine-level train/validation split
[ ] Official FD001 test set, RMSE and NASA scoring function
[ ] Transfer to FD002–FD004
Model Optimization
[ ] TensorFlow Lite conversion for edge deployment
[ ] INT8 quantization
[ ] Inference on Raspberry Pi / Edge TPU
Advanced Features
[ ] Analysis of the learned attention weights
[ ] Uncertainty quantification
[ ] Ensemble methods (Transformer + XGBoost)
Production Readiness
[ ] REST API for model serving
[ ] Docker containerization
[ ] CI/CD pipeline
---
🚀 Getting Started
Installation
```bash
git clone https://github.com/Moez-La/Predictive-maintenance-nasa-cmapss.git
cd Predictive-maintenance-nasa-cmapss
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Run Notebooks
```bash
jupyter notebook
```
Recommended order:
`01_data_exploration.ipynb` — Understand the dataset
`02_feature_engineering.ipynb` — Feature creation and visualization
`03_lstm_baseline.ipynb` — Train the baseline model
`04_transformer_attention.ipynb` — Train the Transformer
---
📚 References
Saxena, A., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA Ames Prognostics Data Repository.
Vaswani, A., et al. (2017). Attention is All You Need. NeurIPS.
Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
---
👤 Author
Moez Chagraoui
🎓 Double Degree: INP-ENSEEIHT Toulouse (ACISE) & ENIT Tunis
💼 Embedded Systems Engineer, with an interest in machine learning
📧 moezchagraoui@gmail.com
🔗 LinkedIn | GitHub
---
📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
