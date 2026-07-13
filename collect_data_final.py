import cv2
import numpy as np
import os
import mediapipe as mp
import winsound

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

actions_ar = ['سكون','نعم','لا','ألم','صداع',
              'حرارة','حساسية','قلب','بطن','تنفس',
              'عين','أذن','أسنان','صرع','سكر',
              'السلام عليكم','دوخة','سعال','ضغط','جرح',
              'زكام','تورم','كسر','إغماء','ربو',
              'التهاب','تعب','جلطة','حرق','غيبوبة']
actions_en = ['Rest','Yes','No','Pain','Headache',
              'Fever','Allergy','Heart','Stomach','Breath',
              'Eye','Ear','Teeth','Epilepsy','Diabetes',
              'Hello','Dizziness','Cough','BloodPressure','Wound',
              'Cold','Swelling','Fracture','Fainting','Asthma',
              'Inflammation','Fatigue','Stroke','Burn','Coma']
actions = np.array(actions_ar)

DATA_PATH = 'Sign_Language_Data_Final'
no_sequences = 80
sequence_length = 12

# ✅ نقطة استئناف: عدّلي هذا الرقم لتكملي من حيث توقفتِ في جلسة لاحقة
START_INDEX = 26

for action in actions:
    for sequence in range(no_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    for action_idx in range(START_INDEX, len(actions)):
        action = actions[action_idx]
        print(f"\n📣 الكلمة {action_idx+1}/30: [ {action} ]")
        winsound.Beep(1500, 800)

        for sequence in range(no_sequences):
            while True:
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                image, results = mediapipe_detection(frame, holistic)
                bg = np.zeros(image.shape, dtype=np.uint8)
                mp_drawing.draw_landmarks(bg, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(bg, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                cv2.putText(bg, f"{actions_en[action_idx]} | {action_idx+1}/30 | Seq {sequence+1}/{no_sequences}",
                            (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                cv2.putText(bg, "Press 's' to record", (15, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                cv2.imshow('Data Collection Final', bg)
                key = cv2.waitKey(10) & 0xFF
                if key == ord('s'):
                    break
                elif key == ord('q'):
                    print(f"⏸️ توقفتِ عند الكلمة رقم {action_idx} (استخدمي هذا الرقم في START_INDEX لاحقًا)")
                    cap.release(); cv2.destroyAllWindows(); exit()

            for frame_num in range(sequence_length):
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                image, results = mediapipe_detection(frame, holistic)
                bg = np.zeros(image.shape, dtype=np.uint8)
                mp_drawing.draw_landmarks(bg, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(bg, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                cv2.putText(bg, f"RECORDING {frame_num+1}/12", (15,120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                cv2.imshow('Data Collection Final', bg)
                np.save(os.path.join(DATA_PATH, action, str(sequence), str(frame_num)), extract_keypoints(results))
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    cap.release(); cv2.destroyAllWindows(); exit()

cap.release(); cv2.destroyAllWindows()
print("🎉 اكتمل التسجيل!")