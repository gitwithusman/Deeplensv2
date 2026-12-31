# DeepLens — Current Viva Preparation (English + Roman Urdu)

**Project:** DeepLens — AI-Based Real and Fake Image Detection  
**Selected checkpoint:** EfficientNet-B0 (`pt-effnetb0-64-e6`)  
**Input resolution:** 64 × 64 RGB  
**Classes:** REAL = 0, FAKE = 1

> Viva honesty note: the ZIP contains the trained checkpoint, MLflow database and recorded run metrics, but it does not contain the source dataset archive or extracted image files. Explain recorded results as saved results. Do not claim that you freshly retrained or independently reproduced them on the viva machine unless you actually do so.

## Teacher's eight sample questions

### 1. Trace one batch through your model. What is the tensor shape after each layer?

**Simple English:** A batch contains several RGB images. For the selected EfficientNet-B0 checkpoint, the model input is eight images of size 64 × 64. The tensor starts as `[8, 3, 64, 64]`. The EfficientNet feature extractor produces `[8, 1280, 2, 2]`. Adaptive average pooling changes it to `[8, 1280, 1, 1]`; flattening gives `[8, 1280]`. The classifier returns two raw logits per image: `[8, 2]`. Softmax converts the two logits into REAL and FAKE probabilities.

**Roman Urdu:** Batch ka matlab images ka group hota hai. Yahan 8 RGB images hain. `3` channels RGB ko show karta hai, aur `64 × 64` image size hai. EfficientNet image se features nikalta hai. Phir adaptive average pooling har feature map ko 1 × 1 karta hai. Flatten tensor ko vector banata hai, aur final linear layer REAL aur FAKE ke 2 scores deti hai.

**Actual DeepLens example:**
```text
Input                 [8, 3, 64, 64]
EfficientNet features [8, 1280, 2, 2]
AdaptiveAvgPool2d     [8, 1280, 1, 1]
Flatten               [8, 1280]
Dropout + Linear      [8, 2]
Softmax               [8, 2]
```
Code: `deeplens/model.py` → `DeepLensNet.forward()`.

### 2. Why do you call optimizer.zero_grad()? What happens if you forget it?

**Simple English:** PyTorch accumulates gradients by default. `optimizer.zero_grad()` clears gradients from the previous batch before calculating gradients for the current batch. If we forget it, gradients from multiple batches accumulate, so the optimizer update is not the intended update for the current batch. This can make training unstable or change the effective learning rate.

**Roman Urdu:** PyTorch gradients ko automatically zero nahi karta; woh add hotay rehtay hain. `zero_grad()` previous batch ke gradients clear karta hai. Agar hum isay bhool jayein to puranay aur naye gradients add ho jayenge, aur model ka weight update expected nahi rahega.

**Actual DeepLens example:**
```python
for x, y in loader:
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
```
Code: `deeplens/train.py` → `train_one_epoch()`.

### 3. What changes when you call model.eval(), and why use torch.no_grad()?

**Simple English:** `model.eval()` switches modules such as Dropout and BatchNorm into evaluation behavior. Dropout stops randomly dropping activations; BatchNorm uses stored running statistics instead of updating them from the current batch. `torch.no_grad()` disables gradient calculation, saving memory and computation during validation and inference. `eval()` and `no_grad()` do different jobs, so both are used.

**Roman Urdu:** `model.eval()` model ko testing mode mein le jata hai. Dropout off ho jata hai aur BatchNorm stored statistics use karta hai. `torch.no_grad()` gradients calculate nahi honay deta, jis se memory aur computation save hoti hai. Dono ka kaam alag hai, is liye validation mein dono use hotay hain.

**Actual DeepLens example:**
```python
model.eval()
with torch.no_grad():
    logits = model(images)
    probabilities = torch.softmax(logits, dim=1)
```

### 4. Which hyperparameters did you tune, over what range, and how many runs?

**Simple English:** The included MLflow database records eight completed runs and two killed/interrupted runs. Across completed runs, architecture varied among MobileNetV3-Small, ResNet18 and EfficientNet-B0; learning rates recorded were 0.001, 0.002 and 0.0005; image sizes were 32, 64 and 96; epoch budgets were 3, 6 and 8. Batch size was 64, optimizer AdamW, weight decay 0.0001 and dropout 0.2 in the recorded runs. The source code declares a wider search space, but not every declared value was explored in these eight runs.

**Roman Urdu:** MLflow database mein 8 completed runs hain aur 2 runs interrupt huay. Completed runs mein 3 architectures compare huay: MobileNetV3-Small, ResNet18 aur EfficientNet-B0. Learning rates 0.001, 0.002 aur 0.0005 record huay; image sizes 32, 64 aur 96; epochs 3, 6 aur 8. Batch size 64, AdamW, weight decay 0.0001 aur dropout 0.2 fixed thay. Is liye yeh kehna sahi nahi ke har declared hyperparameter combination test hua.

**Actual DeepLens example:** `reports/tuning/tuning_report.json` was regenerated from the included SQLite run records. Best validation F1 is 0.9640 for `pt-effnetb0-64-e6`.

### 5. Open MLflow and show your best run. Why is it the best?

**Simple English:** Start MLflow UI from the project root with the command below. Open experiment `DeepLens-AI-Image-Detection`, compare the FINISHED runs, and select `pt-effnetb0-64-e6`. It is the best recorded run because it has the highest validation F1 (0.9640); selection uses validation F1, with validation loss as the tie-breaker. The test set is not used to choose the model.

**Roman Urdu:** MLflow UI run kar ke `DeepLens-AI-Image-Detection` experiment open karna hai. Runs compare kar ke `pt-effnetb0-64-e6` show karein. Is ka validation F1 sab se high, yani 0.9640 hai. Model selection validation data par hui; test data selection ke liye use nahi hua.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```

### 6. What artifacts did you log, and where are they stored?

**Simple English:** MLflow artifacts are stored under `mlartifacts/`, organized by run ID. The selected run has evaluation JSON, model configuration, training curves, validation/test confusion matrices, ROC curves, classification reports and Grad-CAM sample images. The MLflow model artifacts are also stored under `mlartifacts/models/`. The local deployable checkpoint is `models/best_model.pt`.

**Roman Urdu:** Artifacts woh files hoti hain jo run ke results aur evidence save karti hain. DeepLens mein evaluation JSON, model config, loss curves, confusion matrix, ROC curves, classification report aur Grad-CAM images save hain. MLflow artifacts `mlartifacts/` mein aur local checkpoint `models/best_model.pt` mein hai.

### 7. Load the logged model from MLflow and make one prediction.

**Simple English:** The SQLite registry records `DeepLens-Detector` version 2 as READY, and the `champion` alias points to version 2. After installing requirements, load it using the MLflow PyTorch API. Then pass a correctly preprocessed RGB tensor shaped `[1, 3, 64, 64]`, run inference in evaluation/no-grad mode, and apply softmax. Do not call a random tensor prediction a real-image validation; use a real image from the restored dataset for the viva demonstration.

**Roman Urdu:** Registry mein `DeepLens-Detector` ka version 2 READY hai aur `champion` alias isi version ko point karta hai. Requirements install karne ke baad model MLflow se load karein. Image ko training wali preprocessing ke mutabiq `[1,3,64,64]` tensor banayein, phir eval aur no_grad mein inference karein. Viva mein actual image use karein, random tensor ko real image test na kahein.

```python
import mlflow
import torch

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model("models:/DeepLens-Detector@champion")
model.eval()

with torch.no_grad():
    logits = model(image_tensor)          # [1, 2]
    probabilities = torch.softmax(logits, dim=1)
print(probabilities)
```

**Audit limitation:** this environment did not have the `mlflow` package installed, so the registry database and artifacts were verified directly, but this Python loader command still needs a live demonstration after dependency installation.

### 8. Point to the epoch where overfitting starts on your loss plot.

**Simple English:** In the saved six-epoch history, training loss decreases from 0.4794 to 0.0491 and validation loss decreases from 0.4010 to 0.1142. Validation loss decreases at every epoch, so there is no visible overfitting onset within the recorded six epochs. Do not invent an epoch. If a later run shows training loss falling while validation loss rises consistently, that divergence is evidence of overfitting.

**Roman Urdu:** Saved 6 epochs mein training loss bhi kam hota gaya aur validation loss bhi har epoch kam hua. Validation loss 0.4010 se 0.1142 tak aya. Is graph mein overfitting start honay ka koi clear epoch nazar nahi aata. Is liye koi fake epoch mention nahi karna. Agar future graph mein training loss kam aur validation loss barhna start ho to woh overfitting ka signal ho sakta hai.

## Additional conceptual and scenario-based viva questions

### 9. What is the difference between Dataset and DataLoader?

**Simple English:** A Dataset defines how to retrieve one sample and its label. A DataLoader groups samples into batches, controls shuffling and can use worker processes.

**Roman Urdu:** Dataset ek image aur us ka label return karta hai. DataLoader multiple samples ko batch mein group karta hai aur shuffling/batching manage karta hai. DeepLens mein `ImageDataset` sample load karta hai aur `make_loaders()` train, validation aur test loaders banata hai.

### 10. Why do we split data into training, validation and test sets?

**Simple English:** Training data updates weights. Validation data helps choose hyperparameters and checkpoints. Test data gives a final unbiased estimate after model selection. Using test results repeatedly to tune the model causes data leakage.

**Roman Urdu:** Training data se model seekhta hai. Validation data se hum model settings aur best checkpoint choose karte hain. Test data final evaluation ke liye hota hai. Test data ko baar baar tuning ke liye use karna leakage create karta hai.

### 11. Why is CrossEntropyLoss suitable for this classifier?

**Simple English:** The model outputs two raw logits and labels are integer class indices 0 or 1. `CrossEntropyLoss` combines log-softmax and negative log-likelihood internally. Do not apply softmax before passing logits to this loss.

**Roman Urdu:** Hamara model do raw scores yani logits deta hai aur labels integer hain: REAL=0, FAKE=1. `CrossEntropyLoss` classification ke liye suitable hai aur internally log-softmax apply karta hai. Loss se pehle manually softmax nahi lagana.

### 12. What is the difference between logits and probabilities?

**Simple English:** Logits are raw, unnormalised scores from the classifier. Softmax converts them into values between zero and one whose row sums to one. The larger probability indicates the model's preferred class, but it is not proof of authenticity.

**Roman Urdu:** Logits final layer ke raw scores hotay hain. Softmax un scores ko probabilities mein convert karta hai. Dono probabilities ka sum 1 hota hai. High probability model ka confidence-like score hai, authenticity ka proof nahi.

### 13. What is an epoch, batch size and learning rate?

**Simple English:** An epoch is one complete pass over the training set. Batch size is the number of examples processed before an optimizer update. Learning rate controls the step size of weight updates.

**Roman Urdu:** Epoch ka matlab training dataset ka aik complete round. Batch size batata hai aik update se pehle kitni images process hongi. Learning rate batata hai weights kitni bari step se update honge.

### 14. What is backpropagation?

**Simple English:** Backpropagation computes gradients of the loss with respect to model parameters using the chain rule. The optimizer uses these gradients to update weights.

**Roman Urdu:** Backpropagation loss ka model ke weights ke respect mein gradient calculate karta hai. Optimizer in gradients ko use kar ke weights update karta hai.

### 15. What is overfitting, and how can you reduce it?

**Simple English:** Overfitting happens when a model learns training-specific patterns and performs worse on unseen data. Common controls include data augmentation, dropout, weight decay, early stopping, more representative data and simpler models. In the saved DeepLens six-epoch history, validation loss does not turn upward.

**Roman Urdu:** Overfitting tab hoti hai jab model training data ko bohat zyada memorize kar leta hai aur new images par performance down ho jati hai. Isay augmentation, dropout, weight decay, early stopping aur representative dataset se control kar sakte hain. DeepLens ke saved 6-epoch graph mein validation loss barhta nahi.

### 16. What is the purpose of a confusion matrix?

**Simple English:** It counts true positives, true negatives, false positives and false negatives. In DeepLens, FAKE is the positive class. A false positive means a REAL image was incorrectly classified as FAKE; a false negative means a FAKE image was incorrectly classified as REAL.

**Roman Urdu:** Confusion matrix correct aur incorrect predictions ko 4 groups mein show karti hai. DeepLens mein FAKE positive class hai. False positive ka matlab real image ko fake keh dena; false negative ka matlab fake image ko real keh dena.

### 17. Explain precision, recall, F1 and ROC-AUC.

**Simple English:** Precision asks: among images predicted FAKE, how many were truly FAKE? Recall asks: among all truly FAKE images, how many did the model find? F1 is the harmonic mean of precision and recall. ROC-AUC measures ranking/separation across thresholds.

**Roman Urdu:** Precision batati hai model ne jin images ko FAKE kaha un mein kitni waqai fake theen. Recall batata hai total fake images mein se kitni detect hui. F1 precision aur recall ka combined score hai. ROC-AUC different thresholds par classes ko separate karne ki ability show karta hai.

### 18. What is MLflow, and why is it useful?

**Simple English:** MLflow records experiments so runs can be compared. DeepLens logs parameters, epoch metrics, evaluation files and model artifacts. The registry tracks the deployable model and its champion alias.

**Roman Urdu:** MLflow experiments ka record rakhta hai. Is se hum dekh sakte hain kis run mein kaun se parameters thay aur us ki performance kya thi. DeepLens mein parameters, metrics, plots aur model artifacts track hotay hain.

### 19. What is a model checkpoint?

**Simple English:** A checkpoint stores model weights and metadata needed to reconstruct the architecture and preprocessing configuration. DeepLens stores the selected checkpoint at `models/best_model.pt` and its configuration at `models/model_config.json`.

**Roman Urdu:** Checkpoint model ke learned weights aur zaroori metadata save karta hai. Is se baad mein model dobara load kiya ja sakta hai. DeepLens ka main checkpoint `models/best_model.pt` hai.

### 20. What does Grad-CAM explain, and what does it not prove?

**Simple English:** Grad-CAM produces a heat map showing image regions that influenced a class score. It is an explanation aid, not a proof that a highlighted region is manipulated or that the prediction is correct.

**Roman Urdu:** Grad-CAM heatmap show karta hai ke model ke prediction par image ke kin areas ka zyada effect tha. Lekin yeh proof nahi ke woh area fake hai ya model ka result 100% correct hai.

### 21. What happens if the dataset is imbalanced?

**Simple English:** A model may favour the majority class and achieve misleading accuracy. Check per-class precision/recall, confusion matrix and class distribution. DeepLens supports class-weighted loss and a weighted sampler option.

**Roman Urdu:** Agar aik class ki images bohat zyada aur doosri ki kam hon to model majority class ki taraf bias ho sakta hai. Sirf accuracy na dekhein; precision, recall, confusion matrix aur class counts check karein. DeepLens class weights aur weighted sampler support karta hai.

### 22. Why should the test set not be used for hyperparameter selection?

**Simple English:** Repeatedly choosing models based on test performance leaks information from the test set into development. The test result then becomes optimistic. Select using validation metrics and reserve test data for final evaluation.

**Roman Urdu:** Agar hum test score dekh kar baar baar model change karein to test data bhi indirectly training decision ka part ban jata hai. Phir final test result fair nahi rehta. Model validation par choose karein aur test ko final check ke liye bachayein.

### 23. What is reproducibility in machine learning?

**Simple English:** Reproducibility means another run can follow the same data preparation, split, seed, configuration and code to obtain comparable results. Save the dataset source, manifest, random seed, parameters, dependencies and run artifacts.

**Roman Urdu:** Reproducibility ka matlab hai ke same data, split, seed, configuration aur code use kar ke doosra person comparable experiment dobara chala sakay. Is liye dataset, seed, parameters aur artifacts save karna zaroori hai.

### 24. What are the current limitations of your submitted ZIP?

**Simple English:** The trained checkpoint, MLflow database and run artifacts are included. However, the original dataset archive and extracted images are missing, so training and independent re-evaluation cannot be reproduced from this ZIP alone. The audit environment also lacked Flask and MLflow packages, so the live website and MLflow UI still need to be demonstrated after installing requirements.

**Roman Urdu:** ZIP mein trained model, MLflow database aur run artifacts mojood hain. Lekin original dataset ZIP aur extracted images missing hain. Is liye sirf is ZIP se training dobara reproduce nahi ho sakti. Audit environment mein Flask aur MLflow packages bhi missing thay, is liye dependencies install kar ke website aur MLflow UI viva se pehle run karna zaroori hai.

## Viva demonstration checklist

- [ ] Activate the project's virtual environment and install `requirements.txt`.
- [ ] Run `python run.py` and open the local website.
- [ ] Upload a real image from the restored dataset and show the prediction.
- [ ] Explain REAL/FAKE probabilities and the limitations of the model.
- [ ] Show Grad-CAM and explain that it is not proof.
- [ ] Open `mlflow.db` using MLflow UI and show `pt-effnetb0-64-e6`.
- [ ] Compare completed runs and show the `champion` model alias.
- [ ] Load the model from MLflow and make a prediction.
- [ ] Show the training/validation loss curve and explain why no overfitting onset is visible in the six recorded epochs.
- [ ] Be transparent that the dataset must be restored before claiming a fresh retraining.
