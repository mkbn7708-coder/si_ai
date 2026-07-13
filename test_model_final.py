import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# 1. قائمة الكلمات (يجب أن تكون مطابقة تماماً لما تم التدريب عليه)
actions_ar = ['سكون','نعم','لا','ألم','صداع',
              'حرارة','حساسية','قلب','بطن','تنفس',
              'عين','أذن','أسنان','صرع','سكر',
              'السلام عليكم','دوخة','سعال','ضغط','جرح',
              'زكام','تورم','كسر','إغماء','ربو',
              'التهاب','تعب','جلطة','حرق','غيبوبة']

actions = np.array(actions_ar)

# 2. تحميل النموذج الذي تم تدريبه
print("جاري تحميل العقل المدبر... يرجى الانتظار 🧠")
model = load_model('medical_sign_model_final.h5')
print("✅ تم تحميل الموديل بنجاح!")

# 3. إعداد MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def normalize_hand(arr):
    if np.all(arr == 0):
        return arr
    pts = arr.reshape(21, 3)
    wrist = pts[0].copy()
    n = pts - wrist
    m = np.max(np.linalg.norm(n, axis=1))
    if m > 0:
        n = n / m
    return n.flatten()

def extract_keypoints(results):
    lh = np.array([[r.x, r.y, r.z] for r in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[r.x, r.y, r.z] for r in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([normalize_hand(lh), normalize_hand(rh)])

# 4. إعداد متغيرات التشغيل
sequence = []
threshold = 0.60 # نسبة الثقة المطلوبة لكي يطبع الكلمة (60%)
last_prediction = ""

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    print("🎥 الكاميرا تعمل الآن! قم بعمل إشارة (وراقب النتائج هنا في هذه الشاشة)")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame, holistic)
        
        # رسم النقاط على اليدين
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        
        # استخراج النقاط
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        
        # نحتفظ بآخر 12 إطار فقط (نفس حجم نافذة التدريب)
        sequence = sequence[-12:] 
        
        if len(sequence) == 12:
            # التنبؤ
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            max_index = np.argmax(res)
            confidence = res[max_index]
            
            if confidence > threshold:
                prediction = actions[max_index]
                
                # لكي لا يطبع الكلمة مئات المرات في الثانية، نجعله يطبعها إذا تغيرت فقط
                if prediction != last_prediction and prediction != 'سكون':
                    print(f"✅ ترجمة الإشارة: [ {prediction} ] - بثقة {confidence*100:.1f}%")
                    last_prediction = prediction
                elif prediction == 'سكون':
                    last_prediction = "سكون"
                
        # عرض الكاميرا
        cv2.putText(image, "Look at Terminal for Arabic Translation", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, "Press 'q' to Quit", (15, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
        cv2.imshow('Live Test Model', image)
        
        # اضغط q للخروج
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()