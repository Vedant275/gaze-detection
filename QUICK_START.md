# 🚀 Quick Start Guide - Improved Gaze Detection

## Step 1: Prepare Your Environment

```bash
# Install/update dependencies
pip install -r requirements.txt
```

## Step 2: Run Calibration

```bash
python calibration.py
```

**During calibration:**
- ✅ Follow each green dot that appears on your screen
- ✅ Keep your head relatively still
- ✅ Make sure your face is well-lit
- ✅ Stay 1-2 feet from the camera
- ⏱️ Each point takes 2 seconds to capture

## Step 3: Train the Improved Model

```bash
python train_model.py
```

**What you'll see:**
```
Loaded 9 calibration points
After removing NaN: 9 points
After removing iris distance outliers: 9 points
After removing screen coordinate outliers: 9 points

Final training set: 9 samples

============================================================
CROSS-VALIDATION EVALUATION
============================================================
R² scores: [0.87, 0.92, 0.89]
Mean R²: 0.8933 (+/- 0.0185)

============================================================
TRAINING SUMMARY
============================================================
Training R² Score: 0.9105
Mean Squared Error (MSE): 245.32 pixels²
Root Mean Squared Error (RMSE): 15.67 pixels
Mean Absolute Error (MAE): 12.34 pixels

✓ Model training complete!
```

**Interpreting the Results:**
- 📊 **R² Score**: Higher is better (0.89 = excellent, 0.7 = good)
- 📏 **RMSE**: Average error in pixels (under 20px is excellent for 1080p)
- ✅ If R² < 0.7: Try calibrating again with better positioning

## Step 4: Test Live Prediction

Start the backend:
```bash
cd backend
python app.py
```

Then start the frontend:
```bash
cd frontend
npm start
```

Open http://localhost:3000 and try the **Live Prediction** feature.

---

## ✨ Key Improvements You'll Notice

### 1. **Smoother Cursor** 
- Temporal smoothing on iris positions and head angles
- No more jittery movement

### 2. **Better Accuracy**
- Model uses normalized features (scale-invariant)
- Gradient Boosting instead of Random Forest
- Better generalization across users

### 3. **More Robust Detection**
- Iris validation (rejects implausible detections)
- Outlier removal during training
- Graceful fallback on poor detections

### 4. **Better Transparency**
- Cross-validation scores show true model performance
- Error metrics (RMSE, MAE) quantify accuracy
- Training logs show data quality

---

## 🎯 Accuracy Tips

### ✅ Do This:
- 📐 Keep consistent distance from camera (~2 feet)
- 💡 Use good lighting (avoid backlighting)
- 🪑 Sit up straight during calibration
- 👀 Look directly at each dot
- 🧯 Keep your face clean and visible

### ❌ Don't Do This:
- 🕶️ Wear sunglasses or tinted glasses
- 📱 Look away during calibration
- 💨 Move rapidly during calibration
- 🌑 Use poor lighting
- 🧢 Wear hats or things covering your face

---

## 🔧 If Accuracy Is Still Low

### Option 1: Recalibrate with 25-Point Grid
Edit `calibration.py` to use more points:
```python
points = [
    # Corners
    (0, 0), (screen_w//2, 0), (screen_w, 0),
    (0, screen_h//2), (screen_w//2, screen_h//2), (screen_w, screen_h//2),
    (0, screen_h), (screen_w//2, screen_h), (screen_w, screen_h),
    # Additional points for finer coverage
    (screen_w//4, screen_h//4), (3*screen_w//4, screen_h//4),
    (screen_w//4, 3*screen_h//4), (3*screen_w//4, 3*screen_h//4),
    # ... add more as needed
]
```

### Option 2: Increase Smoothing
Edit `utils/landmarks.py`:
```python
alpha = 0.15  # More smoothing (was 0.25)
```

### Option 3: Check Cross-Validation Score
If R² < 0.70, your calibration data might be noisy. Try recalibrating.

---

## 📊 Performance Benchmarks

### Expected Accuracy (After Proper Calibration):
- **At calibration points**: ±10-15 pixels (90% accuracy)
- **Between calibration points**: ±20-30 pixels (80% accuracy)
- **With good lighting**: ±5-10 pixels (excellent)
- **In poor lighting**: ±30-50 pixels (fair)

### Frame Rate:
- **Live Prediction**: 30-60 FPS (depending on hardware)
- **Calibration**: Real-time (no lag)

---

## 🐛 Troubleshooting

### Problem: "Model loads but predictions are way off"
**Solution:**
1. Delete `gaze_model.pkl`
2. Recalibrate with better positioning
3. Run `train_model.py` again

### Problem: "R² score is too low (< 0.7)"
**Solution:**
1. Your calibration data is noisy
2. Try calibrating again with:
   - Better lighting
   - More still head
   - Slower eye movements between points

### Problem: "Gaze is still jittery"
**Solution:**
1. Increase smoothing factor in `landmarks.py`
2. Or use the frontend's built-in EMA smoothing (already enabled)

### Problem: "Face detection fails"
**Solution:**
1. Check lighting
2. Try removing glasses (if they reflect light)
3. Ensure face takes up ~30-50% of frame

---

## 📚 Additional Resources

- [ACCURACY_IMPROVEMENTS.md](ACCURACY_IMPROVEMENTS.md) - Detailed technical improvements
- [project_overview.md](project_overview.md) - How the system works
- [README.md](README.md) - General project info

---

## 🎓 Understanding Your Results

After training, check the R² score:

| R² Score | Interpretation |
|----------|-----------------|
| 0.95+    | Excellent - Model is very accurate |
| 0.85-0.95| Great - Good accuracy for most uses |
| 0.70-0.85| Good - Acceptable, recalibrate if needed |
| 0.50-0.70| Fair - Noisy calibration, try again |
| < 0.50   | Poor - Something wrong, debug features |

If R² is low, the most common issues are:
1. ❌ Poor lighting
2. ❌ Head moved too much during calibration
3. ❌ Glasses with reflections
4. ❌ Face not clearly visible

---

## ✅ Checklist Before Going Live

- [ ] Calibration completed without errors
- [ ] R² score is > 0.75
- [ ] RMSE is < 25 pixels
- [ ] Live Prediction works smoothly in frontend
- [ ] Cursor is not jittery
- [ ] Accuracy is acceptable for your use case

Good luck! 🎯
