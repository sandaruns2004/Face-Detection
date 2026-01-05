# -*- coding: utf-8 -*-
"""
Created on Wed Dec 31 19:40:47 2025

@author: ADMIN
"""

import cv2
import face_recognition

web_cam_feed = cv2.VideoCapture(0)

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
        current_face_image = cv2.GaussianBlur(current_face_image, (99,99), 30)
        current_frame[top:bottom,left:right] = current_face_image
        
        
        cv2.rectangle(current_frame, (left,top),(right,bottom), (0,0,255),2)
    cv2.imshow("Webcame Output ",current_frame)
        
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

web_cam_feed.release()
cv2.destroyAllWindows()         