# ✅ KAGGLE SETUP CHECKLIST - T4x2 GPU (30 Epoch)

## **PRE-UPLOAD (Do this on your local machine)**

- [ ] **Step 1:** Open PowerShell → navigate to: `d:\visual studio code\LopAINangCao`
  ```powershell
  cd "d:\visual studio code\LopAINangCao"
  ```

- [ ] **Step 2:** Create ZIP file with code
  ```powershell
  $files = @(
      "train_sr_model.py",
      "video_super_resolution_4k.py",
      "inference_sr_model.py",
      "requirements_sr.txt"
  )
  Compress-Archive -Path $files -DestinationPath sr_4k_kaggle.zip -Force
  Write-Host "✅ ZIP created!"
  ```
  
  ✅ **Verify:** Should see `sr_4k_kaggle.zip` in folder (size ~300-500 KB)

- [ ] **Step 3:** Setup Kaggle CLI
  ```powershell
  pip install kaggle
  ```

- [ ] **Step 4:** Download Kaggle API Token
  - Go to: https://kaggle.com/settings/account
  - Click "Create New Token" → Downloads `kaggle.json`
  - Move to: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
  
  ✅ **Verify:** File exists at correct path

---

## **KAGGLE WEBSITE (On kaggle.com)**

### Part A: Upload Video Dataset

- [ ] **Go to:** https://kaggle.com/datasets/create
- [ ] **Select folder:** `d:\visual studio code\LopAINangCao\video_dataset\`
  - Should have 9 MP4 files
- [ ] **Name it:** `video-sr-4k-source`
- [ ] **Make Public:** ✅ YES
- [ ] **Create Dataset**
- [ ] **Wait:** Dataset appears at https://kaggle.com/datasets/your-username/video-sr-4k-source
  - May take 1-2 minutes
  - ✅ **Verify:** You can see it in your datasets list

### Part B: Upload Code ZIP

- [ ] **Go to:** https://kaggle.com/datasets/create
- [ ] **Upload file:** `sr_4k_kaggle.zip` (created in Pre-Upload Step 2)
- [ ] **Name it:** `video-sr-4k-code`
- [ ] **Make Public:** ✅ YES
- [ ] **Create Dataset**
- [ ] **Wait:** 1-2 minutes
  - ✅ **Verify:** Dataset shows at https://kaggle.com/datasets/your-username/video-sr-4k-code

---

## **KAGGLE NOTEBOOK (Create & Run)**

### Part C: Create Notebook

- [ ] **Go to:** https://kaggle.com/code/create/notebook
- [ ] **Name it:** `Video-SR-4K-Training-30Epoch`
- [ ] **GPU Setting:** Select **GPU (T4 x 2)** from dropdown
  - If T4x2 unavailable, select **T4 x 1**
- [ ] **Internet:** Turn **ON** (toggle at top right)
- [ ] **Notebooks** → **Edit** → Change notebook name

### Part D: Add Code Cells

Copy-paste each code block from `KAGGLE_SETUP_GUIDE.md` into separate Notebook cells:

- [ ] **CELL 1:** "Mount & Install"
  - Run (⏯️ button)
  - ✅ Should finish in ~2 minutes
  - ✅ Should see: "✅ Code extracted" + "✅ Dependencies installed"

- [ ] **CELL 2:** "Prepare Dataset from Videos (Auto)"
  - Run (⏯️ button)
  - ✅ Should finish in ~5-10 minutes
  - ✅ Should see: "✅ Dataset preparation finished"

- [ ] **CELL 3:** "Train" (Pick ONE version)
  - **Option A:** Single GPU (T4 x1) if T4x2 unavailable
    - Ước tính: ~7-11 hours
  - **Option B:** Dual GPU (T4 x2) if available
    - Ước tính: ~4-6 hours ⭐ Faster!
  - Run (⏯️ button)
  - ⏳ **WAIT:** This will take 4-11 hours
  - ✅ Should see: "✅ Training finished (exit code: 0)"

- [ ] **CELL 4:** "Download Best Model"
  - Run after training finishes
  - ✅ Should list all `.keras` files created

### Part E: Download Model (After Training)

- [ ] **Wait for CELL 3 to finish** (check Output tab)
- [ ] **Output tab** → Scroll down
- [ ] **Download button** next to `models/sr_4k_30epoch.keras` (or similar)
- [ ] ✅ **Save to:** `d:\visual studio code\LopAINangCao\artifacts\`

---

## **POST-TRAINING (Optional)**

- [ ] **Run inference on downloaded model:**
  ```powershell
  python inference_sr_model.py \
    --checkpoint artifacts/sr_4k_30epoch.keras \
    --input_dir demo_inputs \
    --output_dir demo_outputs \
    --mode single_image
  ```
  - ✅ Check output images in `demo_outputs/`

- [ ] **Fine-tune (if quality not good):**
  - Re-upload checkpoint to Kaggle
  - Resume training: `--resume_from_checkpoint --epochs 50`

---

## **COMMON ISSUES & FIXES**

| Error | Fix |
|-------|-----|
| **"Dataset not found"** | Wait 2 mins, refresh Kaggle, check dataset name exactly |
| **"Out of Memory (OOM)"** | Reduce batch_size: 4→2, or increase frame_interval: 5→8 |
| **"Training too slow"** | Use T4x2 instead of T4x1, increase batch_size |
| **"Download fails"** | Right-click model file in Output → Save As |
| **"Module not found"** | Ensure CELL 1 finished successfully |

---

## **QUICK TIMELINE**

| Step | Time | Status |
|------|------|--------|
| 1. Create ZIP + Setup Kaggle CLI | 5 min | ⬜ TODO |
| 2. Upload Datasets (video + code) | 10 min | ⬜ TODO |
| 3. Create Notebook + CELL 1,2 | 10 min | ⬜ TODO |
| 4. **CELL 3: Training** | **4-11 hours** | ⬜ TODO |
| 5. CELL 4 + Download | 5 min | ⬜ TODO |
| **TOTAL** | **~4-11 hours** | ⬜ TODO |

---

## **NEED HELP?**

1. **Error message?** → Share the full error text
2. **Dataset not showing?** → Check https://kaggle.com/settings/account (API token)
3. **GPU quota exceeded?** → Request more in Kaggle settings
4. **Model quality not good?** → Train more epochs or adjust frame_interval

---

**Good luck! 🚀 Bạn cần hỏi gì không?**
