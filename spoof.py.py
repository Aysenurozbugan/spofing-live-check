# ====== fastapi_app.py ======
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import io

app = FastAPI(title="Anti-Spoofing API",
              description="Yüz anti-spoofing tahmin API'si (Live / Spoof)",
              version="1.0")

# ====== 1. Model Yükleme ======
MODEL_PATH = "best_model_anti_spoof.keras"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"{MODEL_PATH} bulunamadı!")

model = load_model(MODEL_PATH)
#model._make_predict_function()  # Tensorflow 2.x için gerekli değil ama bazı eski sürümlerde sorun olabilir

# Class mapping (label → isim)
class_map = {0:'live', 1:'spoof'}  # H5 modelini kaydederken index sırasına göre ayarla

IMG_SIZE = (224,224)

# ====== 2. Görüntü Hazırlama Fonksiyonu ======
def prepare_image(file_bytes):
    try:
        img = load_img(io.BytesIO(file_bytes), target_size=IMG_SIZE)
        img_array = img_to_array(img)/255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Resim işlenemedi: {e}")

# ====== 3. Tahmin Fonksiyonu ======
def predict_image(img_array):
    preds = model.predict(img_array)
    label_index = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    return {"label": class_map[label_index], "confidence": confidence}

# ====== 4. API Endpoints ======

@app.get("/")
async def root():
    return {"message": "Anti-Spoofing API çalışıyor. /predict endpointini kullanabilirsiniz."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.jpg','.jpeg','.png')):
        raise HTTPException(status_code=400, detail="Sadece JPG, JPEG veya PNG uzantılı dosyalar kabul edilir.")
    img_bytes = await file.read()
    img_array = prepare_image(img_bytes)
    result = predict_image(img_array)
    return JSONResponse(content=result)

# ====== 5. Tekrar kullanılabilir Base64 Endpoint (Opsiyonel) ======
import base64
from pydantic import BaseModel

class Base64Image(BaseModel):
    image_base64: str

@app.post("/predict_base64")
async def predict_base64(data: Base64Image):
    try:
        img_bytes = base64.b64decode(data.image_base64)
        img_array = prepare_image(img_bytes)
        result = predict_image(img_array)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Hata: {e}")

# ====== 6. API Çalıştırma ======
# if __name__ == "__main__":


