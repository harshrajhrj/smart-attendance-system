# face detection
# import MTCNN model to face detect and draw boundary boxes
# Article: https://medium.com/the-modern-scientist/multi-task-cascaded-convolutional-neural-network-mtcnn-a31d88f501c8

import cv2 as cv
from mtcnn import MTCNN

detector = MTCNN()

img = cv.imread('../src/sample/gp_1.jpg')
gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

cv.imshow('Gray Image', gray_img)

faces = detector.detect_faces(img)

for face in faces:
    x,y,width,height = face['box']
    extracted_face = img[y:y+height, x:x+width]

    # save each extracted faces for face recognition
    cv.imwrite(f'../src/extracted_faces/extracted_face_{x}_{y}.jpg', extracted_face)
    # cv.rectangle(img, (x,y), (x+width,y+height), (0,255,0), 2)

# cv.imshow('Detected Faces', img)

cv.waitKey(0)
cv.destroyAllWindows()
