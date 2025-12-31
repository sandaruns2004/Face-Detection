# -*- coding: utf-8 -*-
"""
Created on Wed Dec 31 19:18:51 2025

@author: ADMIN
"""

import cv2
import face_recognition

image_to_detect = cv2.imread('sample.jpg')

all_face_locations = face_recognition.face_locations(image_to_detect,model='hog')

print('There are {} faces in here'.format(len(all_face_locations)))

for index,current_face_location in enumerate(all_face_locations):
    top,right,bottom,left = current_face_location
    print('Face {} at top {},right {},bottom {},left {}'.format(index+1,top,right,bottom,left))
    
    current_face_image = image_to_detect[top:bottom,left:right]
    cv2.imshow("Face num "+str(index+1),current_face_image)