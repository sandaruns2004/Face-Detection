# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 23:30:46 2026

@author: ADMIN
"""

import sys
print("PYTHON EXECUTABLE:", sys.executable)

import numpy as np
import cv2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import model_from_json
import face_recognition

web_cam_feed = cv2.VideoCapture(0)

face_expression_model = model_from_json(open("dataset/facial_expression_model_structure.json","r").read())
face_expression_model.load_weights('dataset/facial_expression_model_weights.h5')
emotion_label = ('angry','disgust','fear','happy','sad','supprice','neutral')

all_face_location = []

while True:
    ret,current_frame = web_cam_feed.read()
    curent_frame_small = cv2.resize(current_frame, (0,0),fx=0.25,fy=0.25)
    all_face_locations = face_recognition.face_locations(curent_frame_small,model='hog',number_of_times_to_upsample=2)
    
    for index,current_face_location in enumerate(all_face_locations):
        top,right,bottom,left = current_face_location
        top = top*4
        left = left*4
        right = right*4
        bottom = bottom*4   
        print('Face {} at top {},right {},bottom {},left {}'.format(index+1,top,right,bottom,left))
        
        
        current_face_image = current_frame[top:bottom,left:right]
        
        current_face_image = cv2.cvtColor(current_face_image,cv2.COLOR_BGR2GRAY)
        current_face_image = cv2.resize(current_face_image,(48,48))
        img_pxls = image.img_to_array(current_face_image)
        img_pxls = np.expand_dims(img_pxls, axis=0)
        img_pxls /= 255
        
        prediction = face_expression_model.predict(img_pxls)
        max_index = np.argmax(prediction[0])
        label = emotion_label[max_index]
        
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(current_frame, label, (left,bottom), font, 0.75, (255,255,255),1)
        
        
        cv2.rectangle(current_frame, (left,top),(right,bottom), (0,0,255),2)
    cv2.imshow("Webcame Output ",current_frame)
        
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

web_cam_feed.release()
cv2.destroyAllWindows()         