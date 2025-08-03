import cv2
import mediapipe as mp
import random
import time
from collections import deque
from sklearn.naive_bayes import MultinomialNB
import numpy as np

# إعداد Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# فتح الكاميرا
cap = cv2.VideoCapture(0)

# قائمة الحركات
moves = ["Rock", "Paper", "Scissors"]

# تحويل النص إلى رقم
def move_to_int(move):
    if move == "Rock":
        return 0
    elif move == "Paper":
        return 1
    elif move == "Scissors":
        return 2

# تحويل الرقم إلى نص
def int_to_move(n):
    return moves[n]

# تحليل اليد
def detect_move(landmarks):
    fingers = []

    if landmarks[4].x < landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    for tip in [8, 12, 16, 20]:
        if landmarks[tip].y < landmarks[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    total_fingers = sum(fingers)

    if total_fingers == 0:
        return "Rock"
    elif total_fingers == 5:
        return "Paper"
    elif fingers[1] == 1 and fingers[2] == 1 and fingers[0] == 0 and fingers[3] == 0 and fingers[4] == 0:
        return "Scissors"
    else:
        return "Unknown"

# اختيار حركة تهزم الخصم
def counter_move(predicted_move):
    if predicted_move == "Rock":
        return "Paper"
    elif predicted_move == "Paper":
        return "Scissors"
    elif predicted_move == "Scissors":
        return "Rock"
    else:
        return random.choice(moves)

# من الفائز؟
def get_result(user, computer):
    if user == computer:
        return "Draw"
    elif (user == "Rock" and computer == "Paper") or \
         (user == "Paper" and computer == "Scissors") or \
         (user == "Scissors" and computer == "Rock"):
        return "Computer Wins"
    else:
        return "You Win"

# قاعدة البيانات
X = []  # الحركة السابقة
y = []  # الحركة الحالية
model = MultinomialNB()
trained = False
last_user_move = None

ai_move = ""
game_result = ""
last_time = time.time()

while True:
    success, img = cap.read()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    user_move = "Waiting..."

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
            user_move = detect_move(handLms.landmark)

            # كل ثانيتين تسجل
            if user_move != "Unknown" and time.time() - last_time > 2:
                if last_user_move:
                    X.append([move_to_int(last_user_move)])
                    y.append(move_to_int(user_move))
                    if len(X) >= 5:
                        model.fit(X, y)
                        trained = True

                if trained:
                    predicted_next = int_to_move(model.predict([[move_to_int(user_move)]])[0])
                    ai_move = counter_move(predicted_next)
                    game_result = get_result(user_move, ai_move)
                else:
                    ai_move = random.choice(moves)
                    game_result = get_result(user_move, ai_move)

                last_user_move = user_move
                last_time = time.time()

    # عرض النتائج
    cv2.putText(img, f'Your Move: {user_move}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    if trained:
        cv2.putText(img, f'AI Learning: ON', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    else:
        cv2.putText(img, f'AI Learning: Collecting data...', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.putText(img, f'Computer: {ai_move}', (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 100), 2)
    cv2.putText(img, f'Result: {game_result}', (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Rock Paper Scissors AI", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()