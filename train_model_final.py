import numpy as np, os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

actions_ar = ['سكون','نعم','لا','ألم','صداع',
              'حرارة','حساسية','قلب','بطن','تنفس',
              'عين','أذن','أسنان','صرع','سكر',
              'السلام عليكم','دوخة','سعال','ضغط','جرح',
              'زكام','تورم','كسر','إغماء','ربو',
              'التهاب','تعب','جلطة','حرق','غيبوبة']
actions = np.array(actions_ar)
DATA_PATH = 'Sign_Language_Data_Final'
no_sequences = 80
sequence_length = 12

label_map = {l:i for i,l in enumerate(actions)}
sequences, labels = [], []
for action in actions:
    for seq in range(no_sequences):
        window, valid = [], True
        for f in range(sequence_length):
            p = os.path.join(DATA_PATH, action, str(seq), f"{f}.npy")
            if os.path.exists(p):
                window.append(np.load(p))
            else:
                valid = False; break
        if valid:
            sequences.append(window); labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)
print(f"✅ عدد العينات: {X.shape[0]}")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(12,126)))
model.add(Dropout(0.3))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(Dropout(0.3))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.fit(X_train, y_train, epochs=250, validation_split=0.1)
model.save('medical_sign_model_final.h5')
print("🎉 تم الحفظ")